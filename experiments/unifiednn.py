"""Framework-level training utilities: run multiple models in a single process / CUDA context.

Backend for ``UnifiedNNExecutor``.  Two execution modes:

* :class:`MultiModel` + :class:`UnifiedTrainerEnsemble` — POC-style ensemble
  path used when all jobs share dataset, model and hyperparameters.  N
  sub-models are wrapped in a single ``nn.Module`` and trained with one
  optimizer step that backpropagates ``sum(per_model_losses)``.

* :class:`UnifiedTrainerPerModel` — Taki et al. style path used for CV/HPO
  workloads.  Each sub-model owns its DataLoader, optimizer and AMP scaler;
  a round-robin schedule advances one batch per sub-model on each step so
  CUDA kernels overlap inside one process.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from helpers.hardware import HardwareInfo
from helpers.registries import Registries
from helpers.splitting import Splitter
from helpers.training import JobSpec, TrainingManager
from helpers.utils import Utils


class MultiModel(nn.Module):
    """Stack ``N`` sub-models so they all run on the same input batch.

    Each sub-model is dispatched on its own CUDA stream when the wrapper
    lives on a CUDA device, so the GPU scheduler can interleave kernels
    of independent sub-models instead of serialising them on the default
    stream.  Output tensors are joined with a single ``stack`` after a
    device-wide synchronisation, which is the simplest correct way to
    keep autograd happy across streams.

    Two forward modes:

    * :meth:`forward` — same input ``x`` for every sub-model.  Used by the
      ensemble path where the K members share data.
    * :meth:`forward_per_sub` — distinct input per sub-model, batched as
      ``xs[i]``.  Used by the homogeneous CV/HPO path where each sub-model
      owns its DataLoader but they share architecture and batch_size.

    For classification both methods return ``(n_models, batch, n_classes)``;
    for regression the trailing dim is squeezed to ``(n_models, batch)``.
    """

    def __init__(self, models: list[nn.Module], task: str):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.task = task
        self._streams: list[torch.cuda.Stream] | None = None

    def _ensure_streams(self, device: torch.device) -> None:
        if self._streams is not None or device.type != "cuda":
            return
        self._streams = [torch.cuda.Stream(device=device) for _ in self.models]

    def _post(self, outs: list[torch.Tensor]) -> torch.Tensor:
        if self.task == "regression":
            outs = [o.squeeze(-1) for o in outs]
        return torch.stack(outs, dim=0)

    @staticmethod
    def _wait_streams(streams: list[torch.cuda.Stream], device: torch.device) -> None:
        """Make whatever stream is current wait for ``streams`` before reading
        their outputs. Cheaper than ``torch.cuda.synchronize(device)`` because
        it does not serialise unrelated work happening on other streams (e.g.
        a different bucket's forward in the multi-bucket trainer)."""
        cur = torch.cuda.current_stream(device)
        for s in streams:
            cur.wait_stream(s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(x) for m in self.models])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            with torch.cuda.stream(s):
                outs[i] = m(x)
        self._wait_streams(self._streams, device)
        return self._post(outs)

    def forward_per_sub(self, xs: torch.Tensor) -> torch.Tensor:
        """Distinct input per sub-model. ``xs`` shape: ``(n_models, B, ...)``."""
        device = xs.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(xs[i]) for i, m in enumerate(self.models)])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            with torch.cuda.stream(s):
                outs[i] = m(xs[i])
        self._wait_streams(self._streams, device)
        return self._post(outs)

    def forward_per_sub_subset(
        self, xs: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """Forward only the sub-models in ``indices``. ``xs`` shape:
        ``(len(indices), B, ...)`` — same order as ``indices``.

        Used by the homogeneous CV/HPO trainer when some sub-models have
        already hit their epoch budget and dropped out of the active set.
        """
        device = xs.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([self.models[i](xs[k]) for k, i in enumerate(indices)])
        outs: list[torch.Tensor] = [None] * len(indices)  # type: ignore[list-item]
        for k, i in enumerate(indices):
            with torch.cuda.stream(self._streams[i]):
                outs[k] = self.models[i](xs[k])
        self._wait_streams([self._streams[i] for i in indices], device)
        return self._post(outs)


class MultiLoss(nn.Module):
    """Sum-of-mean-losses across ``N`` sub-models, computed in one fused op."""

    def __init__(self, task: str):
        super().__init__()
        self.task = task

    def forward(self, yp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.task == "regression":
            # yp: (N, B), y: (B,) — one MSE.mean() per sub-model summed
            return ((yp - y.unsqueeze(0)) ** 2).mean(dim=-1).sum()
        # Classification: yp (N, B, C), y (B,)
        n, b, c = yp.shape
        per_sample = F.cross_entropy(
            yp.reshape(n * b, c), y.repeat(n), reduction="none"
        )
        return per_sample.reshape(n, b).mean(dim=-1).sum()


def evaluate_per_model(
    multi: MultiModel,
    loader: DataLoader,
    device: torch.device,
    task: str,
) -> list[dict[str, float]]:
    """Evaluate every sub-model on the loader and return one ``{loss, acc}`` dict each.

    For regression ``acc`` is R² (matching ``TrainingManager._evaluate``).  All
    per-batch reductions stay on the device; only the final aggregation is
    moved to CPU, avoiding ``N`` sync points per batch.
    """
    multi.eval()
    n = len(multi.models)

    if task == "regression":
        ss_res = torch.zeros(n, device=device)
        y_sum = torch.zeros((), device=device)
        y_sq_sum = torch.zeros((), device=device)
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                yp = multi(x)
                ss_res += ((yp - y.unsqueeze(0)) ** 2).sum(dim=-1)
                y_sum += y.sum()
                y_sq_sum += (y ** 2).sum()
                total += x.size(0)
        ss_res_cpu = ss_res.cpu()
        mean_y = (y_sum / total).item() if total > 0 else 0.0
        ss_tot = y_sq_sum.item() - total * (mean_y ** 2)
        return [
            {
                "loss": (ss_res_cpu[i].item() / total) if total > 0 else 0.0,
                "acc": (1.0 - ss_res_cpu[i].item() / ss_tot) if ss_tot > 0 else 0.0,
            }
            for i in range(n)
        ]

    # Classification: vectorized CE + argmax across all sub-models
    loss_sum = torch.zeros(n, device=device)
    correct = torch.zeros(n, dtype=torch.long, device=device)
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = multi(x)
            n_, b, c = yp.shape
            loss_sum += F.cross_entropy(
                yp.reshape(n_ * b, c), y.repeat(n_), reduction="none"
            ).reshape(n_, b).sum(dim=-1)
            correct += (yp.argmax(dim=-1) == y.unsqueeze(0)).sum(dim=-1)
            total += b
    loss_cpu = loss_sum.cpu()
    correct_cpu = correct.cpu()
    return [
        {
            "loss": (loss_cpu[i].item() / total) if total > 0 else 0.0,
            "acc": (correct_cpu[i].item() / total) if total > 0 else 0.0,
        }
        for i in range(n)
    ]


def _build_job_result(
    job: JobSpec,
    *,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    total_time_s: float,
    total_samples: int,
    env_info: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Canonical per-job benchmark result dict for the unified executor.

    Schema mirrors ``TrainingManager.train_one`` so ``ArtifactManager`` writes
    the same columns regardless of executor.  GPU stats are ``None`` because
    the unified executor only monitors at the group level.
    """
    return {
        "job_id": job.job_id,
        "exp_id": job.exp_id,
        "config": {
            "dataset": job.dataset,
            "model": job.model,
            "batch_size": job.batch_size,
            "epochs": job.epochs,
            "lr": job.lr,
            "amp": job.amp,
        },
        "total_time_s": total_time_s,
        "total_samples": total_samples,
        "throughput_sps": (total_samples / total_time_s) if total_time_s > 0 else 0.0,
        "gpu_util_mean": None,
        "gpu_util_max": None,
        "vram_peak_mb": None,
        "energy_j": None,
        "compile": job.compile,
        "early_stopped": False,
        "epochs_run": job.epochs,
        "final_train_loss": train_metrics["loss"],
        "final_train_acc": train_metrics["acc"],
        "final_val_loss": val_metrics["loss"],
        "final_val_acc": val_metrics["acc"],
        "gpu_samples": [],
        "env": env_info,
        "seed": seed,
    }


def _setup_device(gpu_index: int) -> tuple[torch.device, str]:
    device, device_type = Utils.get_device(gpu_index)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    return device, device_type


class UnifiedTrainerEnsemble:
    """Train an ensemble group as one wrapped ``MultiModel`` (Phase 1)."""

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
    ) -> tuple[list[dict[str, Any]], float]:
        if not jobs:
            raise ValueError("No jobs to execute")

        ref = jobs[0]
        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        train_ds, _, n_classes, in_shape = Registries.get_dataset(ref.dataset)
        train_subset, val_subset = Splitter.make_split(train_ds, ref.split)
        if train_subset is None:
            train_subset = train_ds
        if val_subset is None:
            val_subset = train_subset

        # Diverse seeds → diverse weight init (ensemble diversity)
        sub_models: list[nn.Module] = []
        for i, job in enumerate(jobs):
            Utils.set_seed(seeds[i])
            sub_models.append(
                Registries.get_model(
                    job.model,
                    n_classes=n_classes,
                    in_shape=in_shape,
                    dataset=job.dataset,
                )
            )
        Utils.set_seed(base_seed)  # restore for shared dataloader shuffling

        multi = MultiModel(sub_models, task=ref.task).to(device)
        multi = TrainingManager.maybe_compile(multi, ref, device)

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset, val_subset, ref.batch_size, num_workers, device, base_seed
        )

        optimizer, scaler, _ = TrainingManager._make_optimizer_scaler_crit(
            ref, multi, device
        )
        crit = MultiLoss(task=ref.task)

        t0 = time.time()
        for epoch in range(ref.epochs):
            multi.train()
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    with torch.amp.autocast(device_type):
                        loss = crit(multi(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss = crit(multi(x), y)
                    loss.backward()
                    optimizer.step()
            print(
                f"[{ref.exp_id}/unifiednn] epoch {epoch + 1}/{ref.epochs}",
                flush=True,
            )
        T_group = time.time() - t0

        train_metrics_list = evaluate_per_model(multi, train_loader, device, task=ref.task)
        val_metrics_list = evaluate_per_model(multi, val_loader, device, task=ref.task)

        env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)
        train_size = len(train_subset)
        results = [
            _build_job_result(
                job,
                train_metrics=train_metrics_list[i],
                val_metrics=val_metrics_list[i],
                total_time_s=T_group,
                total_samples=train_size * job.epochs,
                env_info=env_info,
                seed=seeds[i],
            )
            for i, job in enumerate(jobs)
        ]

        del train_loader, val_loader, multi
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return results, T_group


def _homogeneity_key(job: JobSpec) -> tuple:
    """Structural signature: jobs that match here can share a fused forward."""
    return (
        job.dataset,
        job.model,
        job.batch_size,
        job.task,
        job.amp,
        job.optimizer,
    )


def group_by_homogeneity(jobs: list[JobSpec]) -> list[list[JobSpec]]:
    """Partition ``jobs`` into buckets that share architecture and batch shape.

    Within a bucket all jobs match on (dataset, model, batch_size, task, amp,
    optimizer) — i.e. they can be wrapped in a single ``MultiModel`` and fed a
    fused forward.  Fields that the bucket allows to differ are exactly the
    ones CV / HPO need to vary: ``split``, ``lr``, ``optimizer_kwargs``, and
    ``epochs``.

    Order is preserved: jobs go into the first bucket whose key matches,
    otherwise a new bucket is created.  This keeps deterministic ordering
    for reproducibility and avoids reshuffling job indices that downstream
    seed bookkeeping relies on.
    """
    buckets: list[list[JobSpec]] = []
    keys: list[tuple] = []
    for job in jobs:
        k = _homogeneity_key(job)
        try:
            idx = keys.index(k)
            buckets[idx].append(job)
        except ValueError:
            keys.append(k)
            buckets.append([job])
    return buckets


class _BucketState:
    """Per-bucket runtime state for the homogeneous trainer.

    Each bucket owns its own ``MultiModel`` (because batch shapes differ
    across buckets — that is precisely why they got split).  Iteration,
    epoch counters and finish times are kept here so the outer loop can
    advance buckets independently and check their progress.
    """

    def __init__(
        self,
        jobs: list[JobSpec],
        seeds: list[int],
        device: torch.device,
        device_type: str,
        train_ds,
        n_classes: int,
        in_shape,
        workers_per_loader: int,
    ):
        ref = jobs[0]
        sub_models: list[nn.Module] = []
        loaders: list[DataLoader] = []
        val_loaders: list[DataLoader] = []
        sizes: list[int] = []
        for i, job in enumerate(jobs):
            Utils.set_seed(seeds[i])
            tr, va = Splitter.make_split(train_ds, job.split)
            if tr is None:
                tr = train_ds
            if va is None:
                va = tr
            sub_models.append(
                Registries.get_model(
                    job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
                )
            )
            tl, vl = TrainingManager.make_dataloaders(
                tr, va, job.batch_size, workers_per_loader, device, seeds[i]
            )
            loaders.append(tl)
            val_loaders.append(vl)
            sizes.append(len(tr))

        multi = MultiModel(sub_models, task=ref.task).to(device)
        multi.train()

        scaler = (
            torch.amp.GradScaler("cuda")
            if (ref.amp and device.type == "cuda")
            else None
        )
        crit: nn.Module = (
            nn.MSELoss(reduction="mean")
            if ref.task == "regression"
            else nn.CrossEntropyLoss(reduction="mean")
        )

        opts: list[torch.optim.Optimizer] = []
        for job, m in zip(jobs, multi.models):
            opt, _, _ = TrainingManager._make_optimizer_scaler_crit(job, m, device)
            opts.append(opt)

        K = len(jobs)
        # Per-bucket "ambient" stream: forward+loss+backward+step queue here so
        # different buckets do not implicitly synchronise via the default
        # stream. Without this, two buckets' kernels serialise on launch even
        # when they could run concurrently on idle SMs.
        self.ambient_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.jobs = jobs
        self.seeds = seeds
        self.multi = multi
        self.loaders = loaders
        self.val_loaders = val_loaders
        self.sizes = sizes
        self.opts = opts
        self.scaler = scaler
        self.crit = crit
        self.device_type = device_type
        self.iters: list[Any] = [iter(tl) for tl in loaders]
        self.epochs_done = [0] * K
        self.max_epochs = [j.epochs for j in jobs]
        self.finish_times: list[float | None] = [None] * K
        self.active = list(range(K))

    def fully_done(self) -> bool:
        return not self.active


class UnifiedTrainerHomogeneous:
    """Train one or more homogeneous buckets in one process.

    Each bucket holds its own ``MultiModel`` (batch_size or other
    structural fields differ across buckets, so a single forward across
    buckets is impossible).  When more than one bucket is present the
    outer loop interleaves their batches so the GPU can overlap their
    kernels: while bucket 1 awaits its backward, bucket 2's forward
    starts launching kernels on a different stream set.  Sequential
    bucket execution (the previous design) was effectively `seq`-equivalent
    for HPO and made E12 take ~2× the wall-clock of MPS/Ray.

    Why fast within each bucket:
    * One Python dispatch per step instead of K (sub-models share one
      ``forward_per_sub`` call).
    * The K sub-models in one bucket run on independent CUDA streams.
    * ``torch.compile`` cache is hit K-1 times within each bucket.
    """

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
    ) -> tuple[list[dict[str, Any]], float]:
        if not jobs:
            raise ValueError("No jobs to execute")

        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        ref = jobs[0]
        train_ds, _, n_classes, in_shape = Registries.get_dataset(ref.dataset)

        # Re-bucket inside the trainer so the dispatcher can stay simple.
        buckets = group_by_homogeneity(jobs)
        seed_for: dict[int, int] = {id(j): seeds[i] for i, j in enumerate(jobs)}

        K_total = len(jobs)
        # K_total sub-models share the CPU; split workers proportionally.
        workers_per_loader = max(0, num_workers // K_total)

        states: list[_BucketState] = [
            _BucketState(
                b,
                [seed_for[id(j)] for j in b],
                device,
                device_type,
                train_ds,
                n_classes,
                in_shape,
                workers_per_loader,
            )
            for b in buckets
        ]
        Utils.set_seed(base_seed)

        t0 = time.time()
        # Sample-normalised round-robin: in each global step every active
        # bucket consumes the same number of training samples, regardless of
        # its batch_size.  Without this, a bucket with large bs finishes its
        # epochs much earlier than a bucket with small bs (E12 had bucket1
        # @bs=128 done at epoch 5 while bucket0 @bs=64 was at epoch 2), and
        # the last ~50% of the run had only one bucket active — no overlap
        # benefit.  Normalising keeps the overlap engaged over the full run.
        while any(not s.fully_done() for s in states):
            active = [s for s in states if not s.fully_done()]
            target_bs = max(s.jobs[0].batch_size for s in active)
            for s in active:
                steps = max(1, target_bs // s.jobs[0].batch_size)
                for _ in range(steps):
                    if s.fully_done():
                        break
                    _step_bucket(s, device, t0)
        # All bucket ambient streams may still hold pending kernels;
        # synchronise once before eval reads weights.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        T_group = time.time() - t0

        env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)
        results: list[dict[str, Any]] = []
        for s in states:
            for i, job in enumerate(s.jobs):
                t_done = s.finish_times[i] if s.finish_times[i] is not None else T_group
                train_m = TrainingManager._evaluate(
                    s.multi.models[i], s.loaders[i], device, task=job.task
                )
                val_m = TrainingManager._evaluate(
                    s.multi.models[i], s.val_loaders[i], device, task=job.task
                )
                results.append(
                    _build_job_result(
                        job,
                        train_metrics=train_m,
                        val_metrics=val_m,
                        total_time_s=t_done,
                        total_samples=s.sizes[i] * job.epochs,
                        env_info=env_info,
                        seed=s.seeds[i],
                    )
                )

        for s in states:
            del s.multi, s.loaders, s.val_loaders, s.opts
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return results, T_group


def _step_bucket(s: _BucketState, device: torch.device, t0: float) -> None:
    """Advance ``s`` by one batch over all its still-active sub-models.

    The body runs inside ``s.ambient_stream`` so kernels of different
    buckets can overlap on the GPU instead of serialising on the default
    stream.  Sub-model forwards inside the MultiModel use the model's own
    stream pool and synchronise back to the ambient stream via wait_stream.
    """
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    still_active: list[int] = []
    for i in list(s.active):
        try:
            x, y = next(s.iters[i])
        except StopIteration:
            s.epochs_done[i] += 1
            print(
                f"[{s.jobs[i].job_id}/unifiednn] epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                flush=True,
            )
            if s.epochs_done[i] >= s.max_epochs[i]:
                s.finish_times[i] = time.time() - t0
                s.active.remove(i)
                continue
            s.iters[i] = iter(s.loaders[i])
            try:
                x, y = next(s.iters[i])
            except StopIteration:
                s.epochs_done[i] = s.max_epochs[i]
                s.finish_times[i] = time.time() - t0
                s.active.remove(i)
                continue
        xs.append(x.to(device, non_blocking=True))
        ys.append(y.to(device, non_blocking=True))
        still_active.append(i)

    if not still_active:
        return

    # Truncate to the smallest active batch (CV last-batch handling).
    min_b = min(x.size(0) for x in xs)
    if any(x.size(0) != min_b for x in xs):
        xs = [x[:min_b] for x in xs]
        ys = [y[:min_b] for y in ys]
    X = torch.stack(xs, dim=0)

    def _do_step():
        for i in still_active:
            s.opts[i].zero_grad(set_to_none=True)

        if s.scaler is not None:
            with torch.amp.autocast(s.device_type):
                yp = s.multi.forward_per_sub_subset(X, still_active)
                losses = [s.crit(yp[k], ys[k]) for k in range(len(still_active))]
                total = torch.stack(losses).sum()
            s.scaler.scale(total).backward()
            for i in still_active:
                s.scaler.step(s.opts[i])
            s.scaler.update()
        else:
            yp = s.multi.forward_per_sub_subset(X, still_active)
            losses = [s.crit(yp[k], ys[k]) for k in range(len(still_active))]
            total = torch.stack(losses).sum()
            total.backward()
            for i in still_active:
                s.opts[i].step()

    if s.ambient_stream is not None:
        with torch.cuda.stream(s.ambient_stream):
            _do_step()
    else:
        _do_step()


class UnifiedTrainerPerModel:
    """Train K heterogeneous jobs in one process, round-robin batch-by-batch (Phase 2 fallback).

    Each sub-model owns its DataLoader, optimizer, AMP scaler and loss
    criterion (necessary when even the structural fields — batch_size,
    architecture — differ across jobs, e.g. an HPO search space that
    sweeps batch_size).  Every iteration of the outer loop advances one
    batch of each still-active sub-model.  No CUDA-stream parallelism: the
    Python-driven round-robin issues kernels one sub-model at a time and
    waits, so streams would not have anything to overlap.
    """

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
    ) -> tuple[list[dict[str, Any]], float]:
        if not jobs:
            raise ValueError("No jobs to execute")

        ref = jobs[0]
        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        train_ds, _, n_classes, in_shape = Registries.get_dataset(ref.dataset)

        K = len(jobs)
        models: list[nn.Module] = []
        train_loaders: list[DataLoader] = []
        val_loaders: list[DataLoader] = []
        train_sizes: list[int] = []
        opts: list[torch.optim.Optimizer] = []
        scalers: list[torch.amp.GradScaler | None] = []
        crits: list[nn.Module] = []

        # K loaders share one process: split the estimator's "workers per
        # job" budget so total worker count matches what it planned for.
        workers_per_loader = max(0, num_workers // K)

        for i, job in enumerate(jobs):
            Utils.set_seed(seeds[i])
            train_subset, val_subset = Splitter.make_split(train_ds, job.split)
            if train_subset is None:
                train_subset = train_ds
            if val_subset is None:
                val_subset = train_subset
            m = Registries.get_model(
                job.model,
                n_classes=n_classes,
                in_shape=in_shape,
                dataset=job.dataset,
            ).to(device)
            m = TrainingManager.maybe_compile(m, job, device)
            m.train()  # set once; never switched off until evaluate()
            models.append(m)

            tl, vl = TrainingManager.make_dataloaders(
                train_subset, val_subset, job.batch_size, workers_per_loader, device, seeds[i]
            )
            train_loaders.append(tl)
            val_loaders.append(vl)
            train_sizes.append(len(train_subset))

            opt, scaler, crit = TrainingManager._make_optimizer_scaler_crit(
                job, m, device
            )
            opts.append(opt)
            scalers.append(scaler)
            crits.append(crit)

        Utils.set_seed(base_seed)

        epochs_done = [0] * K
        max_epochs = [job.epochs for job in jobs]
        iters: list[Any] = [iter(tl) for tl in train_loaders]
        finish_times: list[float | None] = [None] * K
        remaining = K

        t0 = time.time()
        while remaining > 0:
            for i in range(K):
                if epochs_done[i] >= max_epochs[i]:
                    continue
                try:
                    x, y = next(iters[i])
                except StopIteration:
                    epochs_done[i] += 1
                    print(
                        f"[{jobs[i].job_id}/unifiednn] epoch {epochs_done[i]}/{max_epochs[i]}",
                        flush=True,
                    )
                    if epochs_done[i] >= max_epochs[i]:
                        finish_times[i] = time.time() - t0
                        remaining -= 1
                        continue
                    iters[i] = iter(train_loaders[i])
                    try:
                        x, y = next(iters[i])
                    except StopIteration:
                        epochs_done[i] = max_epochs[i]
                        finish_times[i] = time.time() - t0
                        remaining -= 1
                        continue

                m = models[i]
                opt = opts[i]
                scaler = scalers[i]
                crit = crits[i]
                job = jobs[i]

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    with torch.amp.autocast(device_type):
                        out = m(x)
                        if job.task == "regression":
                            out = out.squeeze(-1)
                        loss = crit(out, y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    out = m(x)
                    if job.task == "regression":
                        out = out.squeeze(-1)
                    loss = crit(out, y)
                    loss.backward()
                    opt.step()
        T_group = time.time() - t0

        env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)
        results: list[dict[str, Any]] = []
        for i, job in enumerate(jobs):
            t_done = finish_times[i] if finish_times[i] is not None else T_group
            train_m = TrainingManager._evaluate(
                models[i], train_loaders[i], device, task=job.task
            )
            val_m = TrainingManager._evaluate(
                models[i], val_loaders[i], device, task=job.task
            )
            results.append(
                _build_job_result(
                    job,
                    train_metrics=train_m,
                    val_metrics=val_m,
                    total_time_s=t_done,
                    total_samples=train_sizes[i] * job.epochs,
                    env_info=env_info,
                    seed=seeds[i],
                )
            )

        del models, train_loaders, val_loaders, opts, scalers, crits
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return results, T_group
