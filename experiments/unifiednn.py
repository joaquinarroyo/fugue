"""Framework-level training utilities: run multiple models in a single process / CUDA context.

Backend for ``UnifiedNNExecutor``.  Three execution modes:

* :class:`MultiModel` + :class:`UnifiedTrainerEnsemble` — ensemble path used
  when all jobs share dataset, model and hyperparameters.  N sub-models are
  wrapped in a single ``nn.Module`` and trained with one optimizer step
  that backpropagates ``sum(per_model_losses)``.

* :class:`UnifiedTrainerHomogeneous` — CV / HPO path used when sub-models
  share architecture and ``batch_size`` but vary in ``split`` / ``lr`` /
  ``optimizer_kwargs`` / ``epochs``.  Sub-models are bucketed by
  homogeneity, each bucket holds its own ``MultiModel`` and a single
  bucket-wide fused optimizer with one ``param_group`` per sub-model;
  finished sub-models are masked out via ``epoch_mask`` and frozen with
  ``lr=0`` so the dispatched K stays static (CUDA-Graph-capture friendly).

* :class:`UnifiedTrainerPerModel` — heterogeneous fallback for jobs that
  cannot share a forward (different architecture or ``batch_size``).
  Round-robin across K independent ``(model, optimizer, loader)`` triples.

Performance levers (``mode="reduce-overhead"`` on ``torch.compile``,
fused/foreach optimizers, vectorised loss) are gated to UnifiedNN call
sites only — seq / MPS / Ray comparability with the existing master CSVs
is preserved.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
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


@dataclass(frozen=True)
class UnifiedNNFeatures:
    """Ablation flags for the UnifiedNN executor.

    Each flag toggles one extension over the paper-equivalent baseline
    (Taki et al. 2024).  ``full()`` enables every extension (current
    default behaviour); ``baseline()`` disables all of them.

    * ``streams`` — per-sub-model CUDA streams in :class:`MultiModel`
      and per-bucket "ambient" streams in :class:`_BucketState`.
    * ``fused_loss`` — one fused CE/MSE kernel over ``(K*B, C)`` instead
      of K separate ``nn.CrossEntropyLoss`` / ``nn.MSELoss`` calls.
    * ``fused_optimizer`` — single bucket-wide optimizer with
      ``fused=True``/``foreach=True`` instead of K standalone optimizers.
    * ``batch_rr`` — sample-normalised batch-level round-robin between
      buckets in the homogeneous trainer.  Off → per-epoch round-robin
      (bucket 1 runs 1 epoch, bucket 2 runs 1 epoch, …, then loop).

    Dataset sharing across sub-models is core to the single-process
    UnifiedNN approach (and to the paper-equivalent baseline), so it is
    not toggleable here — both the full and baseline configurations
    reuse a single dataset instance for sub-models that read the same
    name.
    """

    streams: bool = True
    fused_loss: bool = True
    fused_optimizer: bool = True
    batch_rr: bool = True

    @classmethod
    def full(cls) -> "UnifiedNNFeatures":
        return cls()

    @classmethod
    def baseline(cls) -> "UnifiedNNFeatures":
        return cls(
            streams=False,
            fused_loss=False,
            fused_optimizer=False,
            batch_rr=False,
        )

    def to_csv_str(self) -> str:
        """Compact representation for the master_groups CSV column."""
        return (
            f"s:{int(self.streams)},"
            f"fl:{int(self.fused_loss)},"
            f"fo:{int(self.fused_optimizer)},"
            f"br:{int(self.batch_rr)}"
        )


class MultiModel(nn.Module):
    """Stack ``N`` sub-models so they all run on the same input batch.

    By default each sub-model is dispatched on its own CUDA stream when the
    wrapper lives on a CUDA device, so the GPU scheduler can interleave
    kernels of independent sub-models instead of serialising them on the
    default stream.  Output tensors are joined with a single ``stack``
    after a device-wide synchronisation, which is the simplest correct
    way to keep autograd happy across streams.

    Streams can be disabled via ``use_streams=False``.  This is required
    when the wrapper will be wrapped in ``torch.compile(mode="reduce-overhead")``
    because the ``cudagraphs`` backend does not support user-created streams
    inside the captured region (PyTorch issues #114320, #155679, #170241);
    on a single T4 with small models the launch-overhead reduction from
    CUDA Graphs dominates any concurrency the manual streams could offer.

    Two forward modes:

    * :meth:`forward` — same input ``x`` for every sub-model.  Used by the
      ensemble path where the K members share data.
    * :meth:`forward_per_sub` — distinct input per sub-model, batched as
      ``xs[i]``.  Used by the homogeneous CV/HPO path where each sub-model
      owns its DataLoader but they share architecture and batch_size.

    For classification both methods return ``(n_models, batch, n_classes)``;
    for regression the trailing dim is squeezed to ``(n_models, batch)``.
    """

    def __init__(
        self,
        models: list[nn.Module],
        task: str,
        *,
        use_streams: bool = True,
    ):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.task = task
        self.use_streams = use_streams
        self._streams: list[torch.cuda.Stream] | None = None

    def _ensure_streams(self, device: torch.device) -> None:
        if not self.use_streams:
            return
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
        Note: when ``use_streams=False`` (CUDA Graphs path) the homogeneous
        trainer keeps the active set fixed at K via ``epoch_mask`` and
        prefers :meth:`forward_per_sub` to avoid graph-breaking dynamism.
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
                y_sq_sum += (y**2).sum()
                total += x.size(0)
        ss_res_cpu = ss_res.cpu()
        mean_y = (y_sum / total).item() if total > 0 else 0.0
        ss_tot = y_sq_sum.item() - total * (mean_y**2)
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
            loss_sum += (
                F.cross_entropy(yp.reshape(n_ * b, c), y.repeat(n_), reduction="none")
                .reshape(n_, b)
                .sum(dim=-1)
            )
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


def _build_bucket_optimizer(
    jobs: list[JobSpec],
    models: list[nn.Module],
    device: torch.device,
    *,
    collapse: bool = True,
    fused: bool = True,
) -> torch.optim.Optimizer | list[torch.optim.Optimizer]:
    """Build a bucket-wide optimizer with fused/foreach kernels on CUDA.

    UnifiedNN-only helper: avoids touching the shared
    ``TrainingManager._make_optimizer_scaler_crit`` so seq/MPS/Ray
    comparability against existing master CSVs is preserved (commits
    50357aa / 54fe9f0 attempted a global change and had to be reverted).

    Two layouts when ``fused=True`` (default):

    * ``collapse=True`` — when all jobs share ``lr`` and
      ``optimizer_kwargs``, all parameters merge into a single
      ``param_group`` so the fused kernel runs once per ``step()``.  Used
      by the ensemble trainer where all K sub-models share hyperparameters.
    * ``collapse=False`` — one ``param_group`` per sub-model in a single
      optimizer.  Used by the homogeneous bucket trainer where ``lr``
      varies across CV folds / HPO trials, and per-sub-model freeze-on-
      finish (``lr=0``) is required when an ``epoch_mask`` is in play.

    When ``fused=False`` (ablation baseline), return ``list[Optimizer]``
    with one standalone optimizer per sub-model and no ``fused``/
    ``foreach`` kernel hint.  Call sites are responsible for iterating
    the list (``for opt in opts: opt.zero_grad(); opt.step()``).
    """
    name = jobs[0].optimizer.lower()
    first_lr = jobs[0].lr
    first_kwargs = dict(jobs[0].optimizer_kwargs)

    if not fused:
        # Paper-equivalent baseline: one optimizer per sub-model, no
        # fused/foreach kernel hint, K independent zero_grad/step calls.
        opts: list[torch.optim.Optimizer] = []
        for j, m in zip(jobs, models):
            params = list(m.parameters())
            kw = dict(j.optimizer_kwargs)
            match name:
                case "sgd":
                    opts.append(torch.optim.SGD(params, lr=j.lr, **kw))
                case "adam":
                    opts.append(torch.optim.Adam(params, lr=j.lr, **kw))
                case "adamw":
                    opts.append(torch.optim.AdamW(params, lr=j.lr, **kw))
                case _:
                    raise ValueError(f"Unsupported optimizer: {name}")
        return opts

    use_fused = device.type == "cuda"
    all_same = all(
        j.lr == first_lr and dict(j.optimizer_kwargs) == first_kwargs for j in jobs
    )
    if collapse and all_same:
        all_params: list[torch.nn.Parameter] = []
        for m in models:
            all_params.extend(m.parameters())
        param_groups: list[dict[str, Any]] = [
            {"params": all_params, "lr": first_lr, **first_kwargs}
        ]
    else:
        param_groups = [
            {"params": list(m.parameters()), "lr": j.lr, **dict(j.optimizer_kwargs)}
            for j, m in zip(jobs, models)
        ]
    match name:
        case "sgd":
            return torch.optim.SGD(param_groups, lr=first_lr, foreach=use_fused)
        case "adam":
            return torch.optim.Adam(param_groups, lr=first_lr, fused=use_fused)
        case "adamw":
            return torch.optim.AdamW(param_groups, lr=first_lr, fused=use_fused)
        case _:
            raise ValueError(f"Unsupported optimizer: {name}")


def _unfused_loss(
    yp: torch.Tensor,
    Y: torch.Tensor,
    epoch_mask: torch.Tensor | None,
    task: str,
) -> torch.Tensor:
    """Paper-equivalent unfused loss: K independent CE/MSE calls summed.

    Used when ``UnifiedNNFeatures.fused_loss=False``.  ``Y`` shape:
    ``(K, B)`` for the homogeneous trainer (per-sub-model targets),
    ``(B,)`` for the ensemble trainer (shared target).  ``epoch_mask``
    is honoured only when provided and non-trivial (homogeneous path).
    """
    K = yp.shape[0]
    total = yp.new_zeros(())
    if Y.dim() == 1:
        # Ensemble path: shared target across all sub-models.
        if task == "regression":
            for i in range(K):
                total = total + F.mse_loss(yp[i], Y)
        else:
            for i in range(K):
                total = total + F.cross_entropy(yp[i], Y)
        return total
    # Homogeneous path: per-sub-model target, optional mask.
    if task == "regression":
        for i in range(K):
            li = F.mse_loss(yp[i], Y[i])
            if epoch_mask is not None:
                li = li * epoch_mask[i]
            total = total + li
    else:
        for i in range(K):
            li = F.cross_entropy(yp[i], Y[i])
            if epoch_mask is not None:
                li = li * epoch_mask[i]
            total = total + li
    return total


class UnifiedTrainerEnsemble:
    """Train an ensemble group as one wrapped ``MultiModel`` (Phase 1)."""

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
        features: UnifiedNNFeatures = UnifiedNNFeatures.full(),
    ) -> tuple[list[dict[str, Any]], float]:
        if not jobs:
            raise ValueError("No jobs to execute")

        ref = jobs[0]
        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        # Dataset sharing is core to the single-process UnifiedNN approach
        # (and to the paper-equivalent baseline): the K sub-models share a
        # single ``train_ds`` (and the derived split subsets).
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

        # Streams are mutually exclusive with torch.compile(mode="reduce-overhead"):
        # the cudagraphs backend rejects user-created streams inside the captured
        # region (PyTorch issues #114320, #155679, #170241).  When compile is on
        # we drop streams in favor of CUDA Graph replay; when off we keep streams
        # for the eager kernel-overlap path that drove the E01–E06 wins.
        use_streams = features.streams and not ref.compile
        multi = MultiModel(sub_models, task=ref.task, use_streams=use_streams).to(
            device
        )

        # Build optimizer BEFORE compile so it holds refs to the original
        # parameters; torch.compile's OptimizedModule proxies attribute access
        # but binding the optimizer to the live params keeps grad ownership clear.
        optimizer = _build_bucket_optimizer(
            jobs, list(multi.models), device, fused=features.fused_optimizer
        )
        scaler = (
            torch.amp.GradScaler("cuda")
            if (ref.amp and device.type == "cuda")
            else None
        )
        crit = MultiLoss(task=ref.task) if features.fused_loss else None

        multi = TrainingManager.maybe_compile(
            multi, ref, device, mode="reduce-overhead"
        )

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset,
            val_subset,
            ref.batch_size,
            num_workers,
            device,
            base_seed,
            drop_last_train=True,
        )

        # Optimizer dispatch: single fused optimizer vs list of K standalones.
        opt_list: list[torch.optim.Optimizer] = (
            optimizer if isinstance(optimizer, list) else [optimizer]
        )

        def _zero() -> None:
            for o in opt_list:
                o.zero_grad(set_to_none=True)

        def _step() -> None:
            for o in opt_list:
                o.step()

        def _compute_loss(yp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            if crit is not None:
                return crit(yp, y)
            return _unfused_loss(yp, y, None, ref.task)

        t0 = time.time()
        for epoch in range(ref.epochs):
            multi.train()
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                _zero()
                if scaler is not None:
                    with torch.amp.autocast(device_type):
                        loss = _compute_loss(multi(x), y)
                    scaler.scale(loss).backward()
                    for o in opt_list:
                        scaler.step(o)
                    scaler.update()
                else:
                    loss = _compute_loss(multi(x), y)
                    loss.backward()
                    _step()
            print(
                f"[{ref.exp_id}/unifiednn] epoch {epoch + 1}/{ref.epochs}",
                flush=True,
            )
        T_group = time.time() - t0

        train_metrics_list = evaluate_per_model(
            multi, train_loader, device, task=ref.task
        )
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
        features: UnifiedNNFeatures = UnifiedNNFeatures.full(),
    ):
        ref = jobs[0]
        self.features = features
        sub_models: list[nn.Module] = []
        loaders: list[DataLoader] = []
        val_loaders: list[DataLoader] = []
        sizes: list[int] = []
        # Dataset sharing is core to the single-process UnifiedNN approach:
        # every sub-model splits off the shared ``train_ds`` passed in by
        # the trainer.
        for i, job in enumerate(jobs):
            Utils.set_seed(seeds[i])
            tr, va = Splitter.make_split(train_ds, job.split)
            if tr is None:
                tr = train_ds
            if va is None:
                va = tr
            sub_models.append(
                Registries.get_model(
                    job.model,
                    n_classes=n_classes,
                    in_shape=in_shape,
                    dataset=job.dataset,
                )
            )
            # drop_last_train=True keeps train batches at static shape so the
            # vectorised loss + (optional) CUDA Graph capture see uniform K*B*…
            # tensors; val keeps drop_last=False so accuracy uses the full holdout.
            tl, vl = TrainingManager.make_dataloaders(
                tr,
                va,
                job.batch_size,
                workers_per_loader,
                device,
                seeds[i],
                drop_last_train=True,
            )
            loaders.append(tl)
            val_loaders.append(vl)
            sizes.append(len(tr))

        # Streams are dropped when compile is on; see MultiModel docstring.
        # Also dropped when the streams ablation flag is off (paper baseline).
        use_streams = features.streams and not ref.compile
        multi = MultiModel(sub_models, task=ref.task, use_streams=use_streams).to(
            device
        )
        multi.train()

        scaler = (
            torch.amp.GradScaler("cuda")
            if (ref.amp and device.type == "cuda")
            else None
        )

        K = len(jobs)
        print(
            f"  [unifiednn/bucket] {ref.exp_id} K={K} compile={ref.compile} "
            f"device={device.type} use_streams={multi.use_streams} "
            f"features={features.to_csv_str()}",
            flush=True,
        )
        # Bucket-wide single optimizer with one param_group per sub-model.
        # collapse=False is required so each sub-model's lr can be set to 0.0
        # individually when it finishes its epoch budget (freeze-on-finish),
        # which lets us keep a fixed K active set for graph-capture stability.
        # When fused_optimizer=False (ablation baseline) returns list[Optimizer].
        opt_fused = _build_bucket_optimizer(
            jobs,
            list(multi.models),
            device,
            collapse=False,
            fused=features.fused_optimizer,
        )

        # Compile AFTER optimizer is wired: parameters stay valid because
        # ``torch.compile`` only rewrites the dispatch path, not the params.
        # ``maybe_compile(multi, ...)`` would only compile ``multi.forward``;
        # the homogeneous trainer calls ``forward_per_sub`` so we compile
        # that method directly.  The two ``MultiModel`` forwards have
        # incompatible input shapes ((B, …) vs (K, B, …)) so we cannot
        # alias one to the other without a dispatch fork.
        if ref.compile and device.type == "cuda":
            print(
                f"  [compile] torch.compile({ref.model}.forward_per_sub, "
                f"mode=reduce-overhead) [bucket]",
                flush=True,
            )
            try:
                multi.forward_per_sub = torch.compile(  # type: ignore[method-assign]
                    multi.forward_per_sub, mode="reduce-overhead"
                )
                print(
                    f"  [compile] ok ({ref.model}.forward_per_sub)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"  [compile] failed ({ref.model}.forward_per_sub): {exc}",
                    flush=True,
                )

        # Per-bucket "ambient" stream: forward+loss+backward+step queue here so
        # different buckets do not implicitly synchronise via the default
        # stream. Without this, two buckets' kernels serialise on launch even
        # when they could run concurrently on idle SMs.  Disabled when
        # ``ref.compile`` is on: with multiple buckets each holding its own
        # captured CUDA Graph, replays on parallel ambient streams race on
        # the CUDAGraph trees manager's internal state (manifests as an
        # async device-side assert that disappears under
        # ``CUDA_LAUNCH_BLOCKING=1``).  When compile is on we serialise on
        # the default stream and rely on graph-replay throughput rather than
        # cross-bucket stream interleaving.
        # Also gated by the streams ablation flag: without per-sub-model
        # streams there is no overlap to preserve across buckets either.
        self.ambient_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device)
            if (device.type == "cuda" and not ref.compile and features.streams)
            else None
        )
        self.jobs = jobs
        self.seeds = seeds
        self.multi = multi
        self.loaders = loaders
        self.val_loaders = val_loaders
        self.sizes = sizes
        self.opt_fused = opt_fused
        self.scaler = scaler
        self.device_type = device_type
        self.iters: list[Any] = [iter(tl) for tl in loaders]
        self.epochs_done = [0] * K
        self.max_epochs = [j.epochs for j in jobs]
        self.finish_times: list[float | None] = [None] * K
        # Per-sub-model loss-mask: 1.0 while training, 0.0 once the sub-model
        # exhausts its epoch budget.  Combined with lr=0 freeze on the
        # corresponding param_group, finished sub-models keep producing
        # batches (for static shape) without their weights moving.
        self.epoch_mask = torch.ones(K, device=device)
        self.active_count = K

    def fully_done(self) -> bool:
        return self.active_count == 0


class UnifiedTrainerHomogeneous:
    """Train one or more homogeneous buckets in one process.

    Each bucket holds its own ``MultiModel`` (batch_size or other
    structural fields differ across buckets, so a single forward across
    buckets is impossible).  When more than one bucket is present the
    outer loop interleaves their batches so the GPU can overlap their
    kernels: while bucket 1 awaits its backward, bucket 2's forward
    starts launching kernels on a different ambient stream.  Sequential
    bucket execution (the previous design) was effectively `seq`-equivalent
    for HPO and made E12 take ~2× the wall-clock of MPS/Ray.

    Why fast within each bucket:
    * One Python dispatch per step instead of K (sub-models share one
      ``forward_per_sub`` call).
    * One vectorised loss kernel and one fused optimizer step per training
      iteration, regardless of K (see ``_vectorized_loss`` and
      ``_build_bucket_optimizer``).
    * When ``ref.compile`` is on: ``torch.compile(mode="reduce-overhead")``
      captures the per-step kernel sequence into a CUDA Graph, replacing
      per-launch CPU dispatch with graph replay.  Per-sub-model side
      streams are dropped (incompatible with cudagraphs capture; see
      ``MultiModel`` docstring) — kernel parallelism comes from graph
      replay throughput, not stream interleaving.
    * When ``ref.compile`` is off: per-sub-model side streams inside
      ``MultiModel`` keep the eager kernel-overlap path active.
    """

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
        features: UnifiedNNFeatures = UnifiedNNFeatures.full(),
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
        # K_total sub-models share the CPU; split workers proportionally, but
        # never collapse a loader to 0 workers when at least 2 are available
        # globally — a 0-worker DataLoader runs in the main process and blocks
        # the GPU enqueue loop on every batch (the dominant host-bound cost on
        # E14/E15 with K large vs CPUs).
        workers_per_loader = max(min(2, num_workers), num_workers // K_total)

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
                features=features,
            )
            for b in buckets
        ]
        Utils.set_seed(base_seed)

        t0 = time.time()
        if features.batch_rr:
            # Sample-normalised batch-level round-robin: in each global step
            # every active bucket consumes the same number of training
            # samples, regardless of its batch_size.  Without this, a bucket
            # with large bs finishes its epochs much earlier than a bucket
            # with small bs (E12 had bucket1 @bs=128 done at epoch 5 while
            # bucket0 @bs=64 was at epoch 2), and the last ~50% of the run
            # had only one bucket active — no overlap benefit.  Normalising
            # keeps the overlap engaged over the full run.
            while any(not s.fully_done() for s in states):
                active = [s for s in states if not s.fully_done()]
                target_bs = max(s.jobs[0].batch_size for s in active)
                for s in active:
                    steps = max(1, target_bs // s.jobs[0].batch_size)
                    for _ in range(steps):
                        if s.fully_done():
                            break
                        _step_bucket(s, device, t0)
        else:
            # Paper-equivalent per-epoch round-robin between buckets:
            # bucket 1 runs 1 epoch, bucket 2 runs 1 epoch, …, then loop
            # until every bucket has consumed its epoch budget.  Within a
            # bucket all K sub-models still advance together (the unit of
            # homogeneity-fusion is the bucket; the ablation toggles only
            # the inter-bucket scheduling, not the intra-bucket forward).
            while any(not s.fully_done() for s in states):
                for s in states:
                    if s.fully_done():
                        continue
                    epoch_target = min(s.epochs_done) + 1
                    while min(s.epochs_done) < epoch_target and not s.fully_done():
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
            del s.multi, s.loaders, s.val_loaders, s.opt_fused
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return results, T_group


def _bucket_opt_list(s: _BucketState) -> list[torch.optim.Optimizer]:
    """Normalise the bucket optimizer to a list (single fused vs K standalones)."""
    return s.opt_fused if isinstance(s.opt_fused, list) else [s.opt_fused]


def _step_bucket(s: _BucketState, device: torch.device, t0: float) -> None:
    """Advance ``s`` by one batch over all K sub-models (fixed shape).

    All K sub-models always iterate so the dispatched forward shape stays
    static — required for vectorised loss + CUDA Graph capture stability.
    Sub-models that have exhausted their epoch budget keep consuming
    batches but contribute zero to the loss (``epoch_mask[i]=0``) and have
    their param_group lr frozen at 0, so their weights do not move.

    The body runs inside ``s.ambient_stream`` so kernels of different
    buckets can overlap on the GPU instead of serialising on the default
    stream.  When ``ref.compile`` is on, ``MultiModel.use_streams`` is
    false: kernel-level overlap inside one bucket comes from CUDA Graph
    replay rather than per-sub-model side streams.
    """
    K = len(s.jobs)
    ref = s.jobs[0]
    opt_list = _bucket_opt_list(s)
    fused_opt = not isinstance(s.opt_fused, list)
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for i in range(K):
        try:
            x, y = next(s.iters[i])
        except StopIteration:
            if s.epochs_done[i] < s.max_epochs[i]:
                s.epochs_done[i] += 1
                print(
                    f"[{s.jobs[i].job_id}/unifiednn] "
                    f"epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                    flush=True,
                )
                if s.epochs_done[i] >= s.max_epochs[i]:
                    # Transition to finished: freeze weights and mask out loss
                    # contribution so the static-K forward keeps capturing
                    # cleanly while the sub-model's parameters stay put.
                    s.finish_times[i] = time.time() - t0
                    s.epoch_mask[i] = 0.0
                    if fused_opt:
                        s.opt_fused.param_groups[i]["lr"] = 0.0
                    else:
                        for g in opt_list[i].param_groups:
                            g["lr"] = 0.0
                    s.active_count -= 1
            s.iters[i] = iter(s.loaders[i])
            x, y = next(s.iters[i])
        xs.append(x.to(device, non_blocking=True))
        ys.append(y.to(device, non_blocking=True))

    X = torch.stack(xs, dim=0)
    Y = torch.stack(ys, dim=0)

    def _loss_fn(yp: torch.Tensor) -> torch.Tensor:
        if s.features.fused_loss:
            return _vectorized_loss(yp, Y, s.epoch_mask, ref.task)
        return _unfused_loss(yp, Y, s.epoch_mask, ref.task)

    def _do_step():
        for o in opt_list:
            o.zero_grad(set_to_none=True)

        if s.scaler is not None:
            with torch.amp.autocast(s.device_type):
                yp = s.multi.forward_per_sub(X)
                total = _loss_fn(yp)
            s.scaler.scale(total).backward()
            for o in opt_list:
                s.scaler.step(o)
            s.scaler.update()
        else:
            yp = s.multi.forward_per_sub(X)
            total = _loss_fn(yp)
            total.backward()
            for o in opt_list:
                o.step()

    if s.ambient_stream is not None:
        with torch.cuda.stream(s.ambient_stream):
            _do_step()
    else:
        _do_step()


def _vectorized_loss(
    yp: torch.Tensor,
    Y: torch.Tensor,
    epoch_mask: torch.Tensor,
    task: str,
) -> torch.Tensor:
    """Sum-of-mean per-sub-model loss in one fused kernel call.

    Mirrors the :class:`MultiLoss` pattern (one ``cross_entropy`` over
    ``(K*B, C)`` for classification; one elementwise MSE over ``(K, B)``
    for regression) but takes a per-sub-model ``y`` (``Y`` shape
    ``(K, B)``) since CV / HPO sub-models train on distinct folds.
    ``epoch_mask`` zero-masks finished sub-models' contributions.
    """
    if task == "regression":
        # yp: (K, B), Y: (K, B)
        loss_per_sub = ((yp - Y) ** 2).mean(dim=-1) * epoch_mask
        return loss_per_sub.sum()
    # Classification: yp (K, B, C), Y (K, B)
    n, b, c = yp.shape
    per_sample = F.cross_entropy(
        yp.reshape(n * b, c), Y.reshape(n * b), reduction="none"
    )
    loss_per_sub = per_sample.reshape(n, b).mean(dim=-1) * epoch_mask
    return loss_per_sub.sum()


class UnifiedTrainerPerModel:
    """Train K heterogeneous jobs in one process, round-robin batch-by-batch (Phase 2 fallback).

    Each sub-model owns its DataLoader, optimizer, AMP scaler and loss
    criterion (necessary when even the structural fields — batch_size,
    architecture — differ across jobs, e.g. an HPO search space that
    sweeps batch_size).  Every iteration of the outer loop advances one
    batch of each still-active sub-model.

    When ``features.streams`` is enabled and no job has ``compile=True``,
    each sub-model is dispatched on its own CUDA stream so the GPU
    scheduler can overlap kernels of independent sub-models.  This matters
    most when models are small enough that Python-dispatch latency
    dominates per-batch wall-clock (e.g. SimpleCNN, MobileNetV3-S in HPO).
    Streams are turned off when any job uses ``torch.compile`` because the
    ``cudagraphs`` backend does not support user-created streams.
    """

    @staticmethod
    def run(
        jobs: list[JobSpec],
        gpu_index: int,
        seeds: list[int],
        num_workers: int,
        features: UnifiedNNFeatures = UnifiedNNFeatures.full(),
    ) -> tuple[list[dict[str, Any]], float]:
        if not jobs:
            raise ValueError("No jobs to execute")

        ref = jobs[0]
        base_seed = seeds[0]
        device, device_type = _setup_device(gpu_index)

        # Per-job dataset loading: multi_model workloads have heterogeneous
        # (model, dataset) per job, so we cannot pre-load a single ref dataset.
        # Cache by name to avoid double-loading when several jobs share one
        # (dataset sharing is core to the single-process UnifiedNN approach).
        ds_cache: dict[str, tuple[Any, int, tuple]] = {}

        def _get_ds(name: str) -> tuple[Any, int, tuple]:
            if name not in ds_cache:
                ds, _, n_cls, ishape = Registries.get_dataset(name)
                ds_cache[name] = (ds, n_cls, ishape)
            return ds_cache[name]

        K = len(jobs)
        models: list[nn.Module] = []
        train_loaders: list[DataLoader] = []
        val_loaders: list[DataLoader] = []
        train_sizes: list[int] = []
        opts: list[torch.optim.Optimizer] = []
        scalers: list[torch.amp.GradScaler | None] = []
        crits: list[nn.Module] = []

        # K loaders share one process: split the estimator's "workers per
        # job" budget proportionally, but never collapse a loader to 0
        # workers when at least 2 are available globally — a 0-worker
        # DataLoader runs in the main process and blocks the GPU enqueue
        # loop on every batch.
        workers_per_loader = max(min(2, num_workers), num_workers // K)

        for i, job in enumerate(jobs):
            Utils.set_seed(seeds[i])
            train_ds, n_classes, in_shape = _get_ds(job.dataset)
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
            m.train()  # set once; never switched off until evaluate()

            tl, vl = TrainingManager.make_dataloaders(
                train_subset,
                val_subset,
                job.batch_size,
                workers_per_loader,
                device,
                seeds[i],
                drop_last_train=True,
            )
            train_loaders.append(tl)
            val_loaders.append(vl)
            train_sizes.append(len(train_subset))

            # Build optimizer BEFORE compile (fused/foreach kernels per-job).
            # In the per-model trainer there is only one sub-model per
            # optimizer so the fused/list distinction is moot for K kernels,
            # but we still honour the flag so the optimizer construction is
            # the paper-equivalent plain torch.optim when fused_optimizer=False.
            opt_built = _build_bucket_optimizer(
                [job], [m], device, fused=features.fused_optimizer
            )
            opt = opt_built[0] if isinstance(opt_built, list) else opt_built
            opts.append(opt)
            scalers.append(
                torch.amp.GradScaler("cuda")
                if (job.amp and device.type == "cuda")
                else None
            )
            crits.append(
                nn.MSELoss() if job.task == "regression" else nn.CrossEntropyLoss()
            )

            m = TrainingManager.maybe_compile(m, job, device, mode="reduce-overhead")
            models.append(m)

        Utils.set_seed(base_seed)

        # Per-sub-model CUDA streams enable kernel overlap across the K
        # independent sub-models.  Disabled under torch.compile because
        # cudagraphs does not support user-created streams.
        use_streams = (
            features.streams
            and device.type == "cuda"
            and not any(j.compile for j in jobs)
        )
        streams: list[torch.cuda.Stream] | None = (
            [torch.cuda.Stream(device=device) for _ in range(K)]
            if use_streams
            else None
        )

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

                stream_ctx = (
                    torch.cuda.stream(streams[i])
                    if streams is not None
                    else nullcontext()
                )
                with stream_ctx:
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

        # Drain all per-sub-model streams before evaluation reads weights.
        if streams is not None:
            cur = torch.cuda.current_stream(device)
            for s in streams:
                cur.wait_stream(s)
            torch.cuda.synchronize(device)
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
