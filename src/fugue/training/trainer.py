"""The training side of every strategy: what is common is written once here.

A strategy has two roles (see ``strategies/base.py``): a *dispatcher*, in the
launching process, that decides how jobs are spread; and a *trainer*, in
whichever process trains, that trains them. Every trainer is a
:class:`Trainer`. The class is a template: :meth:`Trainer.run` fixes the order
of the phases — set the job up, train it epoch by epoch, evaluate, record —
and each phase calls *steps* that have a default here:

    load_data · build_models · compile · build_loaders · build_optimizer
    train_epoch · evaluate

A strategy inherits the defaults and overrides a step only when its design
needs to, saying why in ``reasons`` (``SequentialTrainer`` and ``MPSTrainer``
override nothing; the unified model overrides most of them). A plugin trainer
gets the same defaults for free, which is the point: a decision taken for one
strategy — how loaders shuffle, which mode compiles, how evaluation runs —
cannot quietly miss the others, because there is only one place it is made.

The helpers below the class (loaders, evaluation, the per-job row) are module
functions so that the unified model, whose steps work on K stacked members,
builds them the same way as the trainer that trains one.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from fugue.helpers.compiling import DEFAULT_COMPILE_MODE, recorded_compile_mode
from fugue.helpers.hardware import HardwareInfo
from fugue.helpers.optimizers import build_optimizer
from fugue.helpers.registries import DatasetBundle, Registries
from fugue.helpers.splitting import SplitSpec, Splitter
from fugue.helpers.tasks import get_task
from fugue.helpers.utils import Utils
from fugue.training.callbacks import (
    Callback,
    GPUMonitorCallback,
    clock,
    mark_warmup_done,
    steady_vram_mb,
)
from fugue.training.worker import bootstrap

if TYPE_CHECKING:
    pass


# ── What travels to the process that trains ──────────────────────────────────


def _pairs(value: Iterable) -> tuple:
    """Tuples again if a trip through JSON made them lists: a job has to stay
    hashable."""
    return tuple(tuple(pair) for pair in value)


@dataclass(frozen=True)
class JobSpec:
    """Specification for a single training job."""

    job_id: str  # e.g., "demo-cv_fold2" or "demo-hpo_trial3"
    exp_id: str  # e.g., "demo-cv"
    dataset: str
    model: str
    batch_size: int
    epochs: int
    lr: float
    split: SplitSpec
    amp: bool = True
    optimizer: str = "adamw"
    optimizer_kwargs: tuple = ()
    task: str = "classification"
    compile: bool = False
    #: Forwarded to ``torch.compile`` when ``compile`` is on, by every strategy.
    #: Recorded in the results so runs compiled differently are not mixed.
    compile_mode: str = DEFAULT_COMPILE_MODE
    #: Whether the training loader drops its short last batch (see
    #: :func:`make_dataloaders`). Set once per run, the same for every
    #: strategy; ``--keep-last-batch`` turns it off.
    drop_last: bool = True
    #: Max L2 norm of the gradient, clipped before each optimizer step; None
    #: leaves it alone. Only a recipe that needs it sets it (a transformer on
    #: SGD at a high learning rate diverges without it).
    grad_clip: float | None = None
    #: What the workload that built this job wants recorded about it, as pairs
    #: rather than a dict: this dataclass is frozen and travels to spawned
    #: processes and Ray actors, the same reason ``optimizer_kwargs`` is a
    #: tuple. Keys a workload declares in its ``records`` become columns of
    #: master_individual.csv; the rest ride along for whoever reads the job.
    extra: tuple[tuple[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """A plain dict — picklable and JSON-safe — for Ray tasks and Tune."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> JobSpec:
        """The job :meth:`to_dict` wrote; keys it does not know are ignored."""
        known = {f.name: d[f.name] for f in fields(cls) if f.name in d}
        known["split"] = SplitSpec(**d["split"])
        known["optimizer_kwargs"] = _pairs(d.get("optimizer_kwargs", ()))
        known["extra"] = _pairs(d.get("extra", ()))
        return cls(**known)


@dataclass(frozen=True)
class Unit:
    """What one trainer trains in one go: a job and the seed it runs with.

    The seed is the run's base seed plus the job's index in the group, the
    same for every strategy, so a job sees the same initial weights and batch
    order whoever trains it.
    """

    job: JobSpec
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {"job": self.job.to_dict(), "seed": self.seed}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Unit:
        return cls(job=JobSpec.from_dict(d["job"]), seed=int(d["seed"]))


@dataclass(frozen=True)
class UnitOptions:
    """How the process trains, the same for every unit of a group.

    Attributes:
        gpu_index: CUDA device to train on.
        num_workers: DataLoader workers per loader; None for one per CPU.
        monitor_gpu: Sample the device over each job's training. Only a
            strategy that trains one job at a time can attribute the device
            to a job; the others sample it once for the whole group.
        deterministic: Deterministic kernels instead of cuDNN benchmark mode.
        intraop_threads: torch's intra-op thread count. A Ray worker gets one
            thread from its ``num_cpus`` and an MPS client torch's default,
            so carrying the launching process's number is what makes every
            strategy train with the same one.

    The last two default to what the process building the options is set to:
    the launching process, where the CLI chose them (``--deterministic``) and
    nothing has changed the thread count yet. A worker that rebuilds them
    from a dict gets the launching process's values with the rest.
    """

    gpu_index: int = 0
    num_workers: int | None = None
    monitor_gpu: bool = False
    deterministic: bool = field(
        default_factory=lambda: bool(torch.backends.cudnn.deterministic)
    )
    intraop_threads: int = field(default_factory=torch.get_num_threads)


@dataclass
class JobState:
    """One job, set up: what :meth:`Trainer.setup` built and the later phases
    read. Mutable, since training adds the optimizer and evaluation the
    loader it evaluates the training samples with."""

    job: JobSpec
    seed: int
    data: DatasetBundle
    model: Any
    train_subset: Any
    val_subset: Any
    #: The training samples through the test-time transforms (see
    #: ``Splitter.resolve``), for the training metrics.
    train_eval: Any
    train_loader: Any
    val_loader: Any
    #: Samples one epoch trains on (see :func:`trained_samples`).
    train_size: int
    train_eval_loader: Any = None
    opt: Any = None
    scaler: Any = None
    crit: Any = None


# ── The template ─────────────────────────────────────────────────────────────


class Trainer:
    """Trains units: the common path, with a default for every step.

    Constructing one sets the process up to train (:func:`bootstrap`), so a
    trainer lives in the process that trains — once per job for seq, once per
    MPS client and Tune trial, once per Ray actor for all the jobs it is
    handed.
    """

    #: The overridable steps, in the order a job goes through them.
    STEPS: ClassVar[tuple[str, ...]] = (
        "load_data",
        "build_models",
        "compile",
        "build_loaders",
        "build_optimizer",
        "train_epoch",
        "evaluate",
    )

    #: Why this trainer overrides each step it overrides, by step name.
    #: Checked against :meth:`overridden` when the trainer is loaded.
    reasons: ClassVar[dict[str, str]] = {}

    def __init__(
        self, opts: UnitOptions | None = None, callbacks: Sequence[Callback] = ()
    ) -> None:
        self.opts = opts or UnitOptions()
        self.device, self.device_type = bootstrap(self.opts)
        # One worker per CPU when nobody planned a layout (a trainer driven
        # directly); every strategy passes the count it planned.
        self.num_workers = (
            self.opts.num_workers
            if self.opts.num_workers is not None
            else os.cpu_count() or 0
        )
        self.callbacks: list[Callback] = list(callbacks)
        if self.opts.monitor_gpu:
            self.callbacks.append(GPUMonitorCallback(self.opts.gpu_index))

    @classmethod
    def overridden(cls) -> list[str]:
        """The steps this class replaces, in step order."""
        return [
            step
            for step in cls.STEPS
            if getattr(cls, step) is not getattr(Trainer, step)
        ]

    # ── Steps ────────────────────────────────────────────────────────────────

    def load_data(self, job: JobSpec) -> DatasetBundle:
        """The job's dataset: ``(train, test, n_classes, in_shape)``."""
        return Registries.get_dataset(job.dataset)

    def build_models(self, job: JobSpec, data: DatasetBundle) -> nn.Module:
        """The job's model, on the device."""
        return Registries.get_model(
            job.model,
            n_classes=data.n_classes,
            in_shape=data.in_shape,
            dataset=job.dataset,
        ).to(self.device)

    def compile(self, job: JobSpec, model: nn.Module) -> nn.Module:
        """The model compiled in ``job.compile_mode``, or as it was."""
        return maybe_compile(model, job, self.device)

    def build_loaders(
        self, job: JobSpec, train_subset: Any, val_subset: Any, seed: int
    ) -> tuple[DataLoader, DataLoader]:
        """``(train, val)`` loaders, built per job (see :func:`make_dataloaders`)."""
        return make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            self.num_workers,
            self.device,
            seed,
            drop_last=job.drop_last,
        )

    def build_optimizer(
        self, job: JobSpec, model: nn.Module
    ) -> tuple[optim.Optimizer, torch.amp.GradScaler | None, nn.Module]:
        """``(optimizer, AMP scaler or None, loss)`` for the job."""
        return make_optimizer(job, model, self.device)

    def train_epoch(self, state: JobState) -> None:
        """One pass over the training loader: forward, backward, step."""
        job, model, opt, scaler, crit = (
            state.job,
            state.model,
            state.opt,
            state.scaler,
            state.crit,
        )
        device, device_type = self.device, self.device_type
        model.train()
        # How the output has to be shaped before the loss is a property of the
        # task, not of this loop: regression squeezes the last dim, language
        # modelling flattens (B, S, V) into tokens, classification does nothing.
        prepare = get_task(job.task).prepare
        for x, y in state.train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast(device_type):
                    loss = crit(*prepare(model(x), y))
                scaler.scale(loss).backward()
                if job.grad_clip is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), job.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(*prepare(model(x), y))
                loss.backward()
                if job.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), job.grad_clip)
                opt.step()

    def evaluate(self, state: JobState, loader: DataLoader) -> dict[str, float]:
        """``{"loss", "acc"}`` of the job's model over ``loader``."""
        return evaluate_model(
            state.model, loader, self.device, task=state.job.task, amp=state.job.amp
        )

    # ── Phases ───────────────────────────────────────────────────────────────

    def setup(self, unit: Unit) -> JobState:
        """Everything before training: data, split, model, loaders."""
        job, seed = unit.job, unit.seed
        Utils.set_seed(seed)
        data = self.load_data(job)
        # Under "fixed", the dataset's own test split validates.
        train_subset, val_subset, train_eval = Splitter.resolve(
            data.train, data.test, job.split
        )
        model = self.compile(job, self.build_models(job, data))
        train_loader, val_loader = self.build_loaders(
            job, train_subset, val_subset, seed
        )
        return JobState(
            job=job,
            seed=seed,
            data=data,
            model=model,
            train_subset=train_subset,
            val_subset=val_subset,
            train_eval=train_eval,
            train_loader=train_loader,
            val_loader=val_loader,
            train_size=trained_samples(train_loader, len(train_subset)),
        )

    def train_epochs(self, state: JobState) -> tuple[float, float | None]:
        """Train every epoch: ``(total_time_s, steady_vram_mb)``.

        The one loop of the strategies that train a job at a time. The
        optimizer is built before the clock starts.

        When a callback asks for every epoch (``per_epoch``), its hooks run
        after each one with the figures so far, outside both measurements: the
        clock stops before them and restarts after them, and so does the
        memory window (see :func:`mark_warmup_done`), which is therefore read
        once per epoch. Otherwise the clock runs through and the window opens
        once, after the first epoch.
        """
        job, device = state.job, self.device
        state.opt, state.scaler, state.crit = self.build_optimizer(job, state.model)
        per_epoch = any(cb.per_epoch for cb in self.callbacks)
        elapsed = 0.0
        steady: float | None = None
        t0 = clock(device)
        for epoch in range(job.epochs):
            self.train_epoch(state)
            last = epoch == job.epochs - 1
            if per_epoch or last:
                elapsed += clock(device) - t0
                # One epoch has no steady state to measure: blank, as for
                # every strategy.
                now = steady_vram_mb(device) if epoch > 0 else None
                if now is not None:
                    steady = now if steady is None else max(steady, now)
            print(f"[{job.job_id}] epoch {epoch + 1}/{job.epochs}", flush=True)
            if per_epoch:
                for cb in self.callbacks:
                    cb.on_epoch_end(self, state, epoch, elapsed, steady)
                mark_warmup_done(device)
                t0 = clock(device)
            elif epoch == 0:
                mark_warmup_done(device)
        return elapsed, steady

    def record(
        self,
        state: JobState,
        total_time_s: float,
        train_metrics: Mapping[str, float | None],
        val_metrics: Mapping[str, float | None],
        steady: float | None,
    ) -> dict[str, Any]:
        """The job's row (see :func:`job_result`)."""
        monitor = next(
            (cb for cb in self.callbacks if isinstance(cb, GPUMonitorCallback)), None
        )
        return job_result(
            state.job,
            seed=state.seed,
            pid=os.getpid(),
            total_time_s=total_time_s,
            total_samples=state.train_size * state.job.epochs,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            vram_steady_mb=steady,
            env=HardwareInfo.get_env_info(gpu_index=self.opts.gpu_index),
            gpu=monitor.summary() if monitor is not None else None,
            gpu_samples=monitor.samples if monitor is not None else None,
        )

    def release(self, state: JobState) -> None:
        """Free the job's model and loaders, and the allocator's cache.

        The next job in this process — seq trains them one after another, a
        Ray actor is handed several — starts from the same empty allocator.
        """
        state.model = state.opt = state.scaler = state.crit = None
        state.train_loader = state.val_loader = state.train_eval_loader = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def run(self, unit: Unit) -> dict[str, Any]:
        """Train one unit and return its row: the template every strategy that
        trains a job at a time goes through."""
        state = self.setup(unit)
        for cb in self.callbacks:
            cb.on_train_begin(self, state)
        state.train_eval_loader = make_eval_loader(
            state.train_eval,
            state.job.batch_size,
            self.num_workers,
            self.device,
            state.seed,
        )
        total_time_s, steady = self.train_epochs(state)
        for cb in self.callbacks:
            cb.on_train_end(self, state)
        # Training metrics over the training samples through the test-time
        # transforms, not over the shuffled, augmented loader the model
        # trained from.
        train_metrics = self.evaluate(state, state.train_eval_loader)
        val_metrics = self.evaluate(state, state.val_loader)
        row = self.record(state, total_time_s, train_metrics, val_metrics, steady)
        self.release(state)
        return row


# ── Shared pieces, used by every trainer ─────────────────────────────────────


@contextlib.contextmanager
def eval_context(device: torch.device, amp: bool) -> Iterator[None]:
    """How every strategy evaluates: in the job's precision, without
    searching convolution algorithms.

    A job trained under AMP is evaluated under the same autocast, as timm,
    Lightning and the Hugging Face Trainer do; losses still reduce in fp32
    (autocast's policy for them). And cudnn.benchmark is off: evaluation
    runs once, so timing algorithms for its shapes never pays back, and the
    search reserves workspace. Evaluating in fp32 with the search on made
    cuDNN reserve ~5 GB for the unified model's stacked grouped
    convolutions (T4, E01), reported as the group's peak VRAM.
    """
    cudnn = torch.backends.cudnn
    with (
        cudnn.flags(
            enabled=cudnn.enabled,
            benchmark=False,
            deterministic=cudnn.deterministic,
            allow_tf32=cudnn.allow_tf32,
        ),
        torch.amp.autocast(device.type, enabled=amp and device.type == "cuda"),
    ):
        yield


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str = "classification",
    amp: bool = False,
) -> dict[str, float]:
    """Evaluate the model on a loader: ``{"loss", "acc"}``.

    What "acc" means is the task's business — a hit rate, an R², a token
    accuracy — and so is the loop that computes it, since a streaming R²
    cannot be expressed as a per-batch average. See ``helpers.tasks``.
    """
    # Evaluated eager, in every strategy. A model compiled with
    # reduce-overhead re-captures CUDA graphs for the eval-mode, no-grad
    # forward, and that capture ran inside the group's clock for seq, mp
    # and Ray but not for the unified model, which evaluates eager. What is
    # measured is training, not how fast each strategy gets its eval graphs.
    model = getattr(model, "_orig_mod", model)
    model.eval()
    with eval_context(device, amp):
        return get_task(task).evaluate(model, loader, device)


class CachingTrainer(Trainer):
    """A trainer that keeps every dataset it loads, for one that trains
    several jobs in one process (a Ray actor, a unified-model bucket).

    Still an override of ``load_data``: each subclass says in ``reasons``
    why keeping them is part of its design.
    """

    def __init__(
        self, opts: UnitOptions | None = None, callbacks: Sequence[Callback] = ()
    ) -> None:
        super().__init__(opts, callbacks)
        self._datasets: dict[str, DatasetBundle] = {}

    def load_data(self, job: JobSpec) -> DatasetBundle:
        if job.dataset not in self._datasets:
            self._datasets[job.dataset] = Registries.get_dataset(job.dataset)
        return self._datasets[job.dataset]


def make_scaler(job: JobSpec, device: torch.device) -> torch.amp.GradScaler | None:
    """The AMP gradient scaler a job trains with, or None without AMP on CUDA."""
    return torch.amp.GradScaler("cuda") if (job.amp and device.type == "cuda") else None


def make_optimizer(
    job: JobSpec,
    model: nn.Module,
    device: torch.device,
) -> tuple[optim.Optimizer, torch.amp.GradScaler | None, nn.Module]:
    """Build optimizer, AMP scaler, and loss criterion from a JobSpec."""
    opt = build_optimizer(
        job.optimizer, model.parameters(), lr=job.lr, **dict(job.optimizer_kwargs)
    )
    scaler = make_scaler(job, device)
    crit: nn.Module = get_task(job.task).criterion()
    return opt, scaler, crit


def make_dataloaders(
    train_subset,
    val_subset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
    drop_last: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Create train and val DataLoaders with standard benchmark settings.

    By default (``drop_last``, the job's) the training loader drops the
    short last batch, for every strategy: every step then has the same
    shape. Kept, it made torch.compile recompile at the end of the first
    epoch with the batch dimension symbolic, and Inductor lays out a graph
    with dynamic shapes NCHW (pytorch#102670): a dense model compiled
    channels_last trained NCHW from its second epoch on, while the unified
    model, whose vmap graphs stay static, did not. Shuffled every epoch, the
    samples dropped are different each time. A training set smaller than one
    batch keeps its only batch.
    """
    use_pin = device.type == "cuda"
    mp_ctx = "fork" if num_workers > 0 else None
    w_init_fn = Utils.make_worker_init_fn(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        # The order of the batches is the job's, from its own seed, in every
        # strategy -- not whatever the global RNG holds by the time the
        # loader is first iterated, which differs by strategy.
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
        worker_init_fn=w_init_fn,
        multiprocessing_context=mp_ctx,
        drop_last=drop_last and len(train_subset) >= batch_size,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
        worker_init_fn=w_init_fn,
        multiprocessing_context=mp_ctx,
    )
    return train_loader, val_loader


def trained_samples(loader: DataLoader, dataset_size: int) -> int:
    """How many samples an epoch of *loader* trains on.

    Not ``len(dataset)``: the training loader drops its short last batch
    (see :func:`make_dataloaders`), and counting the dataset would credit
    every strategy with samples it never saw.
    """
    if loader.drop_last:
        return len(loader) * (loader.batch_size or 0)
    return dataset_size


def make_eval_loader(
    dataset, batch_size: int, num_workers: int, device: torch.device, seed: int
) -> DataLoader:
    """A loader for one evaluation pass: in order, every sample, no shuffle.

    Used for the training metrics, which were read from the training
    loader itself -- shuffled, augmented and, in the unified model, with
    ``drop_last``. Not persistent: it is iterated once.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=Utils.make_worker_init_fn(seed),
        multiprocessing_context="fork" if num_workers > 0 else None,
    )


def maybe_compile(model: nn.Module, job: JobSpec, device: torch.device) -> nn.Module:
    """Apply torch.compile in ``job.compile_mode`` if requested and the device is CUDA.

    The mode comes from the job, not from the caller: every strategy
    compiles the same way, so a comparison between them is a comparison
    between strategies.

    A failure is raised: the job's row says ``compile=True``, and training
    it eagerly would record a measurement of something else. A campaign
    survives it, since ``campaign.run_matrix`` moves on to the next cell.
    """
    if not (job.compile and device.type == "cuda"):
        return model
    mode = job.compile_mode
    print(
        f"  [compile] torch.compile({job.model}, mode={mode}) [{job.job_id}]",
        flush=True,
    )
    model = cast(nn.Module, torch.compile(model, mode=mode))
    print(f"  [compile] ok ({job.model}) [{job.job_id}]", flush=True)
    return model


def job_record_fields(job: JobSpec) -> dict[str, Any]:
    """The per-job result fields that come from the job, not from training.

    Which slice of the data it trained on, how it was compiled, and what
    the workload attached to it. Part of :func:`job_result`.
    """
    return {
        "split_id": job.split.split_id,
        "train_frac": job.split.train_frac,
        "compile_mode": recorded_compile_mode(job.compile, job.compile_mode),
        "drop_last": job.drop_last,
        "extra": dict(job.extra),
    }


def job_result(
    job: JobSpec,
    *,
    seed: int,
    pid: int | None,
    total_time_s: float,
    total_samples: int,
    train_metrics: Mapping[str, float | None],
    val_metrics: Mapping[str, float | None],
    vram_steady_mb: float | None,
    env: dict[str, Any],
    epochs_run: int | None = None,
    gpu: Mapping[str, Any] | None = None,
    gpu_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One job's result, the dict ``RunRecord`` writes as its row.

    Built here for every strategy: four copies of it existed, and the one
    that forgot a field wrote a blank column with no error anywhere.

    Args:
        pid: the process that trained the job.
        epochs_run: epochs trained, when a scheduler may have stopped it.
        gpu: this job's own GPU metrics. Left out by a strategy that samples
            the device for the whole group, where they are None rather than a
            plausible-looking zero.
    """
    gpu = gpu or {}
    epochs_run = job.epochs if epochs_run is None else epochs_run
    return {
        "job_id": job.job_id,
        "exp_id": job.exp_id,
        "pid": pid,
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
        "throughput_sps": total_samples / total_time_s if total_time_s > 0 else 0.0,
        "gpu_util_mean": gpu.get("gpu_util_mean"),
        "gpu_util_max": gpu.get("gpu_util_max"),
        "vram_peak_mb": gpu.get("vram_peak_mb"),
        "vram_steady_mb": vram_steady_mb,
        "energy_j": gpu.get("energy_j"),
        "compile": job.compile,
        "early_stopped": epochs_run < job.epochs,
        "epochs_run": epochs_run,
        "final_train_loss": train_metrics.get("loss"),
        "final_train_acc": train_metrics.get("acc"),
        "final_val_loss": val_metrics.get("loss"),
        "final_val_acc": val_metrics.get("acc"),
        "gpu_samples": gpu_samples or [],
        "env": env,
        "seed": seed,
        **job_record_fields(job),
    }
