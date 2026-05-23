"""Profile the b0b222d UnifiedTrainerEnsemble hot path for direct comparison.

Run after `git checkout b0b222d -- experiments/unifiednn.py experiments/executors.py experiments/cli.py`.
Captures the same 30 mid-training steps as scripts/profile_unifiednn.py so the
two outputs can be diffed side-by-side.

Usage:
    git checkout b0b222d -- experiments/unifiednn.py experiments/executors.py experiments/cli.py
    python scripts/profile_old_unifiednn.py 2>&1 | tee /tmp/profile_e01_OLD.txt
    git checkout HEAD -- experiments/unifiednn.py experiments/executors.py experiments/cli.py
"""

from __future__ import annotations

import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import experiments.unifiednn as un
from experiments.unifiednn import (
    MultiLoss,
    MultiModel,
)
from experiments.workloads import EnsembleWorkload
from helpers.registries import Registries
from helpers.splitting import Splitter
from helpers.training import TrainingManager
from helpers.utils import Utils


def run_with_profile(jobs, gpu_index, seeds, num_workers):
    """Manually replicate UnifiedTrainerEnsemble.run but profile steps 50-80."""
    if not jobs:
        raise ValueError("No jobs to execute")
    ref = jobs[0]
    base_seed = seeds[0]
    device, device_type = un._setup_device(gpu_index)
    train_ds, _, n_classes, in_shape = Registries.get_dataset(ref.dataset)
    train_subset, val_subset = Splitter.make_split(train_ds, ref.split)
    if train_subset is None:
        train_subset = train_ds
    if val_subset is None:
        val_subset = train_subset
    sub_models = []
    for i, job in enumerate(jobs):
        Utils.set_seed(seeds[i])
        sub_models.append(
            Registries.get_model(
                job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
            )
        )
    Utils.set_seed(base_seed)
    multi = MultiModel(sub_models, task=ref.task).to(device)
    multi = TrainingManager.maybe_compile(multi, ref, device)
    train_loader, _ = TrainingManager.make_dataloaders(
        train_subset, val_subset, ref.batch_size, num_workers, device, base_seed
    )
    optimizer, scaler, _ = TrainingManager._make_optimizer_scaler_crit(
        ref, multi, device
    )
    crit = MultiLoss(task=ref.task)

    profile_start_step = 50
    profile_end_step = 80
    step = 0
    prof = None
    for _epoch in range(ref.epochs):
        multi.train()
        for x, y in train_loader:
            if step == profile_start_step:
                prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    with_stack=False,
                )
                prof.__enter__()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type), record_function("forward+loss"):
                    loss = crit(multi(x), y)
                with record_function("backward"):
                    scaler.scale(loss).backward()
                with record_function("opt.step"):
                    scaler.step(optimizer)
                    scaler.update()
            else:
                with record_function("forward+loss"):
                    loss = crit(multi(x), y)
                with record_function("backward"):
                    loss.backward()
                with record_function("opt.step"):
                    optimizer.step()
            step += 1
            if step == profile_end_step:
                prof.__exit__(None, None, None)
                print("\n=== TOP 20 BY CPU SELF TIME ===")
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
                print("\n=== TOP 20 BY CUDA SELF TIME ===")
                print(
                    prof.key_averages().table(sort_by="cuda_time_total", row_limit=20)
                )
                return


def main() -> None:
    exp_id = "E01"
    seed = 42
    gpu = 0
    workload = EnsembleWorkload()
    jobs = workload.generate_jobs(exp_id, seed=seed)
    seeds = [seed + i for i in range(len(jobs))]
    print(f"Profiling OLD {exp_id} K={len(jobs)} (b0b222d)")
    print("Will capture steps 50..80 (after warmup).")
    t0 = time.time()
    run_with_profile(jobs, gpu, seeds, num_workers=8)
    print(f"\nTotal wall: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
