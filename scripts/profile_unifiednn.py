"""Profile UnifiedNN E01 hot path to locate residual overhead vs b0b222d.

Wraps _run_lockstep with torch.profiler around ~30 mid-training steps.
Reports top-20 CPU and CUDA self-time ops. Run on the same hardware as
the benchmarks (T4) to compare against the b0b222d simple loop.

Usage: python scripts/profile_unifiednn.py
"""

from __future__ import annotations

import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import experiments.unifiednn as un
from experiments.unifiednn import (
    UnifiedNNFeatures,
    UnifiedTrainer,
    _BucketState,
    _vectorized_loss,
)
from experiments.workloads import EnsembleWorkload


def _profiled_lockstep(s: _BucketState, device: torch.device) -> None:
    """Replacement for _run_lockstep that profiles 30 batches mid-training."""
    ref = s.jobs[0]
    loader = s.loaders[0]
    multi = s.multi
    opt = s.opt_fused
    scaler = s.scaler
    device_type = s.device_type
    task = ref.task
    loss_fn = _vectorized_loss if s.features.fused_loss else un._unfused_loss

    multi.train()
    profile_start_step = 50  # warmup
    profile_end_step = 80  # capture 30 steps
    step = 0
    prof: profile | None = None
    for _epoch in range(ref.epochs):
        for x, y in loader:
            if step == profile_start_step:
                prof = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    with_stack=False,
                )
                prof.__enter__()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type), record_function("forward+loss"):
                    total = loss_fn(multi.forward(x), y, None, task)
                with record_function("backward"):
                    scaler.scale(total).backward()
                with record_function("opt.step"):
                    scaler.step(opt)
                    scaler.update()
            else:
                with record_function("forward+loss"):
                    total = loss_fn(multi.forward(x), y, None, task)
                with record_function("backward"):
                    total.backward()
                with record_function("opt.step"):
                    opt.step()
            step += 1
            if step == profile_end_step:
                assert prof is not None
                prof.__exit__(None, None, None)
                print("\n=== TOP 20 BY CPU SELF TIME ===")
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
                print("\n=== TOP 20 BY CUDA SELF TIME ===")
                print(
                    prof.key_averages().table(sort_by="cuda_time_total", row_limit=20)
                )
                return


def main() -> None:
    import sys

    exp_id = "E01"
    seed = 42
    gpu = 0
    # Pass --no-vmap to force vectorized_fwd=False (streams path).
    vmap = "--no-vmap" not in sys.argv

    # Build jobs the same way the CLI does
    workload = EnsembleWorkload()
    jobs = workload.generate_jobs(exp_id, seed=seed)
    seeds = [seed + i for i in range(len(jobs))]

    # Patch _run_lockstep with the profiled version
    un._run_lockstep = _profiled_lockstep  # type: ignore[assignment]

    features = UnifiedNNFeatures(vectorized_fwd=vmap)
    print(f"Profiling {exp_id} K={len(jobs)} features={features.to_csv_str()}")
    print("Will capture steps 50..80 (after warmup).")

    t0 = time.time()
    UnifiedTrainer.run(jobs, gpu, seeds, num_workers=8, features=features)
    print(f"\nTotal wall: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
