"""The training side of every strategy: what is common is written once here.

A strategy (``strategies/base.py``) runs in the launching process and decides
how a group's units are spread; its *trainer*, in whichever process trains,
trains them. Every trainer is a
:class:`Trainer`. The class is a template: :meth:`Trainer.run` fixes the order
of the phases — set the unit up, train it epoch by epoch, evaluate, record —
and each phase calls *steps* that have a default here:

    load_data · build_models · compile · build_loaders · build_optimizer
    train_epoch · evaluate

What a trainer trains is a :class:`Unit`: the jobs one step loop trains
together. seq, MPS and Ray train units of one job; the unified model trains a
bucket of K, stacked into one model. Every step takes the unit (or the state
:meth:`Trainer.setup` built for it) with the same signature in every trainer,
and answers per job where it answers about jobs — :meth:`Trainer.evaluate`
returns one entry per job, :meth:`Trainer.run` one row per job. The defaults
here train units of one job; a trainer that trains K overrides them, and
accepts everything the defaults accept. How many processes train, and which
units go to which, is the strategy's business, not the unit's.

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
from typing import Any, ClassVar, cast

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
    ClockCallback,
    VramWindowCallback,
)
from fugue.training.worker import bootstrap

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
    """What one trainer trains with one step loop: its jobs and their seeds.

    One job for seq, MPS and Ray; a bucket of K for the unified model, whose
    members share one stacked model, one optimizer and one data stream. A
    unit reads one dataset. Where it trains — the launching process, an MPS
    client, a Ray actor — is the strategy's decision, not the unit's.

    Each seed is the run's base seed plus the job's index in the group, the
    same for every strategy, so a job sees the same initial weights and batch
    order whoever trains it.
    """

    jobs: tuple[JobSpec, ...]
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        # Lists coming back from JSON (or a caller) become tuples: a unit is
        # frozen and travels to spawned processes.
        object.__setattr__(self, "jobs", tuple(self.jobs))
        object.__setattr__(self, "seeds", tuple(int(x) for x in self.seeds))
        if not self.jobs:
            raise ValueError("a unit needs at least one job")
        if len(self.seeds) != len(self.jobs):
            raise ValueError(
                f"a unit needs one seed per job: {len(self.seeds)} seeds "
                f"for {len(self.jobs)} jobs"
            )
        if len({j.dataset for j in self.jobs}) > 1:
            raise ValueError(
                "a unit reads one dataset, got "
                f"{sorted({j.dataset for j in self.jobs})}"
            )

    @classmethod
    def of(cls, job: JobSpec, seed: int) -> Unit:
        """A unit of one job."""
        return cls((job,), (seed,))

    def __len__(self) -> int:
        return len(self.jobs)

    @property
    def dataset(self) -> str:
        """The dataset every job of the unit reads."""
        return self.jobs[0].dataset

    @property
    def job(self) -> JobSpec:
        """The job of a unit of one job; an error for a larger one."""
        return self.jobs[self._only()]

    @property
    def seed(self) -> int:
        """The seed of a unit of one job; an error for a larger one."""
        return self.seeds[self._only()]

    def _only(self) -> int:
        if len(self.jobs) != 1:
            raise ValueError(
                f"this unit has {len(self.jobs)} jobs; a trainer that trains "
                "one job at a time takes units of one (Unit.of(job, seed))"
            )
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "jobs": [j.to_dict() for j in self.jobs],
            "seeds": list(self.seeds),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Unit:
        return cls(
            jobs=tuple(JobSpec.from_dict(j) for j in d["jobs"]),
            seeds=tuple(int(x) for x in d["seeds"]),
        )


@dataclass(frozen=True)
class UnitOptions:
    """How the process trains, the same for every unit of a group.

    Attributes:
        gpu_index: CUDA device to train on.
        num_workers: DataLoader workers per loader; None for one per CPU.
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
    deterministic: bool = field(
        default_factory=lambda: bool(torch.backends.cudnn.deterministic)
    )
    intraop_threads: int = field(default_factory=torch.get_num_threads)


@dataclass
class Loaders:
    """A unit's data, one entry per job, in the unit's job order.

    Jobs that cut the data the same way may share one loader: the same object
    then appears at each of their positions.
    """

    train: list[DataLoader]
    val: list[DataLoader]
    #: The training samples through the test-time transforms (see
    #: ``Splitter.resolve``), for the training metrics.
    train_eval: list[Any]
    #: Samples one epoch trains on (see :func:`trained_samples`).
    sizes: list[int]


class UnitState:
    """What :meth:`Trainer.setup` built for a unit and the later phases read.

    The base of every trainer's state: :class:`JobState` for a unit of one
    job, the unified model's bucket state for K. Every step that runs after
    setup takes one.
    """

    unit: Unit


@dataclass
class JobState(UnitState):
    """A unit of one job, set up. Mutable, since training adds the optimizer
    and evaluation the loader it evaluates the training samples with."""

    unit: Unit
    data: DatasetBundle
    model: Any
    loaders: Loaders
    train_eval_loader: Any = None
    opt: Any = None
    scaler: Any = None
    crit: Any = None

    @property
    def job(self) -> JobSpec:
        return self.unit.job

    @property
    def seed(self) -> int:
        return self.unit.seed

    @property
    def train_loader(self) -> DataLoader:
        return self.loaders.train[0]

    @property
    def val_loader(self) -> DataLoader:
        return self.loaders.val[0]

    @property
    def train_eval(self) -> Any:
        return self.loaders.train_eval[0]

    @property
    def train_size(self) -> int:
        return self.loaders.sizes[0]


def _job_state(state: UnitState) -> JobState:
    """``state`` as the default steps read it: a unit of one job."""
    if not isinstance(state, JobState):
        raise TypeError(
            f"the default steps train units of one job; got {type(state).__name__}"
        )
    return state


# ── The template ─────────────────────────────────────────────────────────────


class Trainer:
    """Trains units: the common path, with a default for every step.

    The defaults train units of one job (:meth:`Unit.of`); a trainer that
    trains K at once overrides the steps with the same signatures.

    Constructing one sets the process up to train (:func:`bootstrap`), so a
    trainer lives in the process that trains — once per job for seq, once per
    MPS client and Tune trial, once per Ray actor for all the units it is
    handed, once per part of the plan for the unified model.

    Every trainer carries the two measurements, :attr:`clock` and
    :attr:`vram`, whose window it opens and closes itself (see :meth:`notify`).
    """

    #: The overridable steps, in the order a unit goes through them.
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
        self.clock = ClockCallback()
        self.vram = VramWindowCallback()
        #: fugue's measurements, told when training begins and ends; the
        #: trainer opens and closes the clock and memory window itself
        #: (:meth:`notify`). A subclass appends its own.
        self.measures: list[Callback] = [self.clock, self.vram]
        #: Everything else told about training: a strategy's, a plugin's.
        self.callbacks: list[Callback] = list(callbacks)

    @classmethod
    def overridden(cls) -> list[str]:
        """The steps this class replaces, in step order."""
        return [
            step
            for step in cls.STEPS
            if getattr(cls, step) is not getattr(Trainer, step)
        ]

    # ── Steps ────────────────────────────────────────────────────────────────

    def load_data(self, unit: Unit) -> DatasetBundle:
        """The unit's dataset: ``(train, test, n_classes, in_shape)``."""
        return Registries.get_dataset(unit.dataset)

    def build_models(self, unit: Unit, data: DatasetBundle) -> nn.Module:
        """The unit's model, on the device."""
        job = unit.job
        return Registries.get_model(
            job.model,
            n_classes=data.n_classes,
            in_shape=data.in_shape,
            dataset=job.dataset,
        ).to(self.device)

    def compile(self, unit: Unit, model: nn.Module, data: DatasetBundle) -> nn.Module:
        """The model compiled in the job's ``compile_mode``, or as it was."""
        return maybe_compile(model, unit.job, self.device)

    def build_loaders(self, unit: Unit, data: DatasetBundle) -> Loaders:
        """The job's split and its loaders, built per job (see
        :func:`make_dataloaders`). Under "fixed", the dataset's own test
        split validates."""
        job, seed = unit.job, unit.seed
        train_subset, val_subset, train_eval = Splitter.resolve(
            data.train, data.test, job.split
        )
        train_loader, val_loader = make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            self.num_workers,
            self.device,
            seed,
            drop_last=job.drop_last,
        )
        return Loaders(
            train=[train_loader],
            val=[val_loader],
            train_eval=[train_eval],
            sizes=[trained_samples(train_loader, len(train_subset))],
        )

    def build_optimizer(
        self, unit: Unit, model: nn.Module
    ) -> tuple[optim.Optimizer, torch.amp.GradScaler | None, nn.Module | None]:
        """``(optimizer, AMP scaler or None, loss or None)`` for the unit."""
        return make_optimizer(unit.job, model, self.device)

    def train_epoch(self, state: UnitState) -> None:
        """One pass over the training loader: forward, backward, step."""
        s = _job_state(state)
        job, model, opt, scaler, crit = s.job, s.model, s.opt, s.scaler, s.crit
        device, device_type = self.device, self.device_type
        model.train()
        # How the output has to be shaped before the loss is a property of the
        # task, not of this loop: regression squeezes the last dim, language
        # modelling flattens (B, S, V) into tokens, classification does nothing.
        prepare = get_task(job.task).prepare
        for x, y in s.train_loader:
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

    def evaluate(self, state: UnitState, loader: DataLoader) -> list[dict[str, float]]:
        """``{"loss", "acc"}`` over ``loader``, one entry per job of the unit."""
        s = _job_state(state)
        return [
            evaluate_model(s.model, loader, self.device, task=s.job.task, amp=s.job.amp)
        ]

    # ── Callbacks ────────────────────────────────────────────────────────────

    def notify(
        self, event: str, state: UnitState, epoch: int = 0, *, last: bool = False
    ) -> None:
        """Tell every callback ``event`` (``"on_train_begin"``,
        ``"on_epoch_begin"``, ``"on_epoch_end"``, ``"on_train_end"``), and open
        or close the measurement window around it. ``last`` marks the end of
        the last epoch.

        The one place that decides when the clock runs and when the memory
        window opens and is read:

        * No other callback: the window opens once, at the first epoch, and
          closes once, after the last; the memory window resets after the
          first epoch and is read at the close. Nothing synchronises the
          device in between.
        * A callback that acts at every epoch (it overrides ``on_epoch_begin``
          or ``on_epoch_end``): the window pauses around each epoch's events —
          it closes (and the memory is read) before their ``on_epoch_end`` and
          reopens (the memory window reset) after their ``on_epoch_begin`` —
          so whatever they do stays out of the time and out of the memory. One
          that only acts at the start and end of training does not pause it.
        """
        paused = any(
            type(cb).on_epoch_begin is not Callback.on_epoch_begin
            or type(cb).on_epoch_end is not Callback.on_epoch_end
            for cb in self.callbacks
        )
        if event == "on_train_begin":
            for cb in [*self.callbacks, *reversed(self.measures)]:
                cb.on_train_begin(self, state)
        elif event == "on_epoch_begin":
            for cb in self.callbacks:
                cb.on_epoch_begin(self, state, epoch)
            if paused or epoch == 0:
                if epoch > 0:
                    self.vram.warm()
                self.clock.open()
        elif event == "on_epoch_end":
            if paused or last:
                self.clock.close()
                self.vram.read(epoch)
            if not paused and epoch == 0:
                self.vram.warm()
            for cb in self.callbacks:
                cb.on_epoch_end(self, state, epoch)
        elif event == "on_train_end":
            for cb in [*self.measures, *self.callbacks]:
                cb.on_train_end(self, state)
        else:
            raise ValueError(f"unknown event {event!r}")

    def measured(self) -> dict[str, Any]:
        """What the callbacks add to a job's row: time, memory, device."""
        out: dict[str, Any] = {}
        for cb in [*self.measures, *self.callbacks]:
            out.update(cb.fields())
        return out

    # ── Phases ───────────────────────────────────────────────────────────────

    def setup(self, unit: Unit) -> UnitState:
        """Everything before training: data, split and loaders, model."""
        Utils.set_seed(unit.seed)
        data = self.load_data(unit)
        # The loaders before the model, as the unified model builds a bucket:
        # neither the split nor building a loader draws from the global RNG
        # the model's initial weights come from.
        loaders = self.build_loaders(unit, data)
        model = self.compile(unit, self.build_models(unit, data), data)
        return JobState(unit=unit, data=data, model=model, loaders=loaders)

    def train_epochs(self, state: UnitState) -> None:
        """Train every epoch, telling the callbacks before and after each one
        (see :meth:`notify`).

        The one loop of the strategies that train a job at a time. The
        optimizer is built before the first epoch, outside the clock.
        """
        s = _job_state(state)
        job = s.job
        s.opt, s.scaler, s.crit = self.build_optimizer(s.unit, s.model)
        for epoch in range(job.epochs):
            last = epoch == job.epochs - 1
            self.notify("on_epoch_begin", state, epoch)
            self.train_epoch(state)
            self.notify("on_epoch_end", state, epoch, last=last)
            print(f"[{job.job_id}] epoch {epoch + 1}/{job.epochs}", flush=True)

    def record(
        self,
        state: UnitState,
        train_metrics: Mapping[str, float | None],
        val_metrics: Mapping[str, float | None],
    ) -> dict[str, Any]:
        """The job's row (see :func:`job_result`), with what the callbacks
        measured."""
        s = _job_state(state)
        return job_result(
            s.job,
            seed=s.seed,
            pid=os.getpid(),
            total_samples=s.train_size * s.job.epochs,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            env=HardwareInfo.get_env_info(gpu_index=self.opts.gpu_index),
            measured=self.measured(),
        )

    def release(self, state: UnitState) -> None:
        """Free the unit's model and loaders, and the allocator's cache.

        The next unit in this process — seq trains them one after another, a
        Ray actor is handed several — starts from the same empty allocator.
        """
        s = _job_state(state)
        s.model = s.opt = s.scaler = s.crit = None
        s.loaders = Loaders(train=[], val=[], train_eval=[], sizes=[])
        s.train_eval_loader = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def run(self, unit: Unit) -> list[dict[str, Any]]:
        """Train one unit and return its rows, one per job: the template every
        strategy that trains a job at a time goes through."""
        state = self.setup(unit)
        s = _job_state(state)
        self.notify("on_train_begin", state)
        s.train_eval_loader = make_eval_loader(
            s.train_eval,
            s.job.batch_size,
            self.num_workers,
            self.device,
            s.seed,
        )
        self.train_epochs(state)
        self.notify("on_train_end", state)
        # Training metrics over the training samples through the test-time
        # transforms, not over the shuffled, augmented loader the model
        # trained from.
        [train_metrics] = self.evaluate(state, s.train_eval_loader)
        [val_metrics] = self.evaluate(state, s.val_loader)
        row = self.record(state, train_metrics, val_metrics)
        self.release(state)
        return [row]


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
    convolutions (on a T4), reported as the group's peak VRAM.
    """
    cudnn = torch.backends.cudnn
    with (
        cudnn.flags(
            enabled=cudnn.enabled,
            benchmark=False,
            deterministic=cudnn.deterministic,
            allow_tf32=cudnn.allow_tf32,
        ),
        torch.amp.autocast(device.type, enabled=amp),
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

    def load_data(self, unit: Unit) -> DatasetBundle:
        if unit.dataset not in self._datasets:
            self._datasets[unit.dataset] = Registries.get_dataset(unit.dataset)
        return self._datasets[unit.dataset]


def make_scaler(job: JobSpec, device: torch.device) -> torch.amp.GradScaler | None:
    """The loss scaler of a job trained under AMP, on whichever device it runs;
    None without AMP."""
    return torch.amp.GradScaler(device.type) if job.amp else None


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
    """Apply torch.compile in ``job.compile_mode`` if requested.

    The mode comes from the job, not from the caller: every strategy
    compiles the same way, so a comparison between them is a comparison
    between strategies.

    A failure is raised: the job's row says ``compile=True``, and training
    it eagerly would record a measurement of something else. A campaign
    survives it, since ``campaign.run_matrix`` moves on to the next cell.
    """
    if not job.compile:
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


#: The measured fields :func:`job_result` places itself.
_MEASURED = frozenset(
    (
        "total_time_s",
        "gpu_util_mean",
        "gpu_util_max",
        "vram_peak_mb",
        "vram_steady_mb",
        "energy_j",
        "gpu_samples",
    )
)


def job_result(
    job: JobSpec,
    *,
    seed: int,
    pid: int | None,
    total_samples: int,
    train_metrics: Mapping[str, float | None],
    val_metrics: Mapping[str, float | None],
    env: dict[str, Any],
    measured: Mapping[str, Any],
    epochs_run: int | None = None,
) -> dict[str, Any]:
    """One job's result, the dict ``RunRecord`` writes as its row.

    Built here for every strategy: four copies of it existed, and the one
    that forgot a field wrote a blank column with no error anywhere.

    Args:
        pid: the process that trained the job.
        measured: what the trainer's callbacks measured (see
            :meth:`Trainer.measured`): ``total_time_s`` always, and
            ``vram_steady_mb`` and the device's figures when there are any.
            A strategy that samples the device for the whole group leaves the
            device's figures out, and they are None rather than a
            plausible-looking zero.
        epochs_run: epochs trained, when a scheduler may have stopped it.
    """
    epochs_run = job.epochs if epochs_run is None else epochs_run
    total_time_s = float(measured["total_time_s"])
    row = {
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
        "gpu_util_mean": measured.get("gpu_util_mean"),
        "gpu_util_max": measured.get("gpu_util_max"),
        "vram_peak_mb": measured.get("vram_peak_mb"),
        "vram_steady_mb": measured.get("vram_steady_mb"),
        "energy_j": measured.get("energy_j"),
        "compile": job.compile,
        "early_stopped": epochs_run < job.epochs,
        "epochs_run": epochs_run,
        "final_train_loss": train_metrics.get("loss"),
        "final_train_acc": train_metrics.get("acc"),
        "final_val_loss": val_metrics.get("loss"),
        "final_val_acc": val_metrics.get("acc"),
        "gpu_samples": measured.get("gpu_samples") or [],
        "env": env,
        "seed": seed,
        **job_record_fields(job),
    }
    # A callback's own columns (a strategy declares them in records_job). One
    # that names a column the row already has would overwrite it unseen.
    extra = {k: v for k, v in measured.items() if k not in _MEASURED}
    clash = sorted(set(extra) & set(row))
    if clash:
        raise ValueError(
            f"callback columns {clash} collide with columns every job has; rename them"
        )
    row.update(extra)
    return row
