"""Train through the unified model's real entry point, and alone for comparison.

``train_unified`` calls ``train_together`` with the units the dispatcher builds --
what a campaign runs: bucketing, the choice between the lockstep loop and the bucket
dispatcher, the optimizer, the epoch budgets and the final evaluation.
``train_alone`` calls the base ``Trainer.train_epochs``, the loop of every strategy
that trains a job at a time. Neither writes a training step of its own, so a test built on them cannot agree
with a step that nobody runs.

Everything is float64, which keeps rounding far below any tolerance a test needs,
except under mixed precision, which has to run in float16 to be what it is.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

import fugue.helpers.optimizer_builders as builders
import fugue.strategies.unified_model as unified
from fugue.core.options import Features
from fugue.helpers.registries import (
    DATASETS,
    MODELS,
    DatasetBundle,
    register_dataset,
    register_model,
)
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.utils import Utils
from fugue.strategies.stacked_optim import _SlicedStacked
from fugue.training.trainer import JobSpec, JobState, Trainer, Unit, UnitOptions

State = dict[str, torch.Tensor]

TRAIN, TEST, BATCH = 50, 10, 8
#: Under AMP. An overflow skips the step of the whole bucket, which is the one known
#: way for members to differ from training alone; from here these models reach none.
LOSS_SCALE = 1024.0
VOCAB, TOKENS = 7, 5


class _Tokens(nn.Module):
    """``(B, S)`` token ids to ``(B, S, V)`` logits."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 12)
        self.norm = nn.LayerNorm(12)
        self.head = nn.Linear(12, VOCAB)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.embed(x)))


def _convnet(n_classes: int) -> nn.Module:
    """What the bucket rewrites before training is all here: BatchNorm, in-place
    activations and 1x1 convolutions."""
    return nn.Sequential(
        # No bias: BatchNorm cancels it, and Adam would turn the rounding left in
        # its gradient into full steps.
        nn.Conv2d(3, 6, 3, padding=1, bias=False),
        nn.BatchNorm2d(6),
        nn.ReLU(inplace=True),
        nn.Conv2d(6, 4, 1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(2),
        nn.Flatten(),
        nn.Linear(16, n_classes),
    )


def _regressor() -> nn.Module:
    return nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1))


def _data(task: str) -> DatasetBundle:
    draw = torch.Generator().manual_seed(7)

    def side(n: int) -> TensorDataset:
        if task == "classification":
            x = torch.randn(n, 3, 8, 8, generator=draw)
            return TensorDataset(x, torch.randint(0, 4, (n,), generator=draw))
        if task == "regression":
            x = torch.randn(n, 6, generator=draw)
            return TensorDataset(x, x.sum(1) + torch.randn(n, generator=draw))
        ids = torch.randint(0, VOCAB, (n, TOKENS + 1), generator=draw)
        return TensorDataset(ids[:, :-1], ids[:, 1:])

    shape = {"classification": (3, 8, 8), "regression": (6,)}.get(task, (TOKENS,))
    return DatasetBundle(
        side(TRAIN), side(TEST), VOCAB if task == "language_modeling" else 4, shape
    )


def _loader(task: str) -> Callable[[Path, bool], DatasetBundle]:
    return lambda root, download: _data(task)


#: task -> the registered names its jobs use. The names are only reachable while a
#: run is in progress (see ``_environment``).
WORKLOADS: dict[str, tuple[str, Callable[..., nn.Module]]] = {
    "classification": (
        "real_step_conv",
        lambda n_classes, in_shape: _convnet(n_classes),
    ),
    "regression": ("real_step_mlp", lambda n_classes, in_shape: _regressor()),
    "language_modeling": ("real_step_tokens", lambda n_classes, in_shape: _Tokens()),
}


def job(
    i: int,
    optimizer: str = "sgd",
    *,
    lr: float = 0.05,
    epochs: int = 2,
    task: str = "classification",
    split: SplitSpec | None = None,
    amp: bool = False,
    compile: bool = False,
    **optimizer_kwargs: Any,
) -> JobSpec:
    name, _ = WORKLOADS[task]
    return JobSpec(
        job_id=f"j{i}",
        exp_id="demo",
        dataset=name,
        model=name,
        batch_size=BATCH,
        epochs=epochs,
        lr=lr,
        amp=amp,
        compile=compile,
        optimizer=optimizer,
        optimizer_kwargs=tuple(optimizer_kwargs.items()),
        split=split or SplitSpec(kind="fixed"),
        task=task,
    )


@dataclass
class Run:
    """What one unified-model run did, members in the order of the jobs."""

    initial: list[State] = field(default_factory=list)
    final: list[State] = field(default_factory=list)
    #: The seed of the loader each member read: the first job's when shared.
    loader_seeds: list[int] = field(default_factory=list)
    drop_last: list[bool] = field(default_factory=list)
    #: Calls to ``_lockstep_epoch`` and ``_step_bucket``: which loop trained.
    loops: Counter[str] = field(default_factory=Counter)
    #: Calls to each fused optimizer kernel.
    kernels: Counter[str] = field(default_factory=Counter)
    optimizers: list[torch.optim.Optimizer] = field(default_factory=list)
    buckets: int = 0
    #: Each bucket's loss scale at the end, under AMP.
    scales: list[float] = field(default_factory=list)
    compiled: list[bool] = field(default_factory=list)


def _dtype(spec: JobSpec) -> torch.dtype:
    return torch.float32 if spec.amp else torch.float64


def features(
    *, vectorized: bool = True, streams: bool = True, fused_loss: bool = True
) -> Features:
    """The unified model's switches; every one on by default."""
    return Features((("vf", vectorized), ("s", streams), ("fl", fused_loss)))


#: The paper's baseline: one forward and one loss per member.
BASELINE = features(vectorized=False, streams=False, fused_loss=False)


def _environment(stack: ExitStack, *, fused: bool, dtype: torch.dtype) -> None:
    for name, build in WORKLOADS.values():
        register_model(name)(build)
        stack.callback(MODELS.unregister, name)
    for task, (name, _) in WORKLOADS.items():
        register_dataset(name)(_loader(task))
        stack.callback(DATASETS.unregister, name)
    default = torch.get_default_dtype()
    stack.callback(torch.set_default_dtype, default)
    torch.set_default_dtype(dtype)
    # Autocast leaves float64 alone, and its default on a CPU is bfloat16: under AMP
    # the run uses the types it has on a GPU.
    stack.callback(torch.set_autocast_dtype, "cpu", torch.get_autocast_dtype("cpu"))
    torch.set_autocast_dtype("cpu", torch.float16)
    scaler = torch.amp.GradScaler
    stack.enter_context(
        patch.object(torch.amp, "GradScaler", lambda device: scaler(device, LOSS_SCALE))
    )
    # These are CPU tests wherever they run: the tolerances are for one device.
    cpu = (torch.device("cpu"), "cpu")
    stack.enter_context(patch.object(Utils, "get_device", lambda *a, **k: cpu))
    if fused:
        # On CUDA every strategy asks PyTorch for the fused kernels. They exist on
        # the CPU too, behind the same call, so only the question is answered here.
        stack.enter_context(patch.object(builders, "_cuda_params", lambda params: True))
        stack.enter_context(
            patch.object(_SlicedStacked, "_fused_ok", lambda self: True)
        )


def _copy(state: State) -> State:
    # A compiled model's keys carry the wrapper's prefix.
    return {k.removeprefix("module."): v.detach().clone() for k, v in state.items()}


def _states(bucket: Any) -> Iterator[State]:
    for i in range(len(bucket.jobs)):
        if bucket.multi._use_vmap:
            yield _copy(bucket.multi.get_sub_model_state(i))
        else:
            yield _copy(bucket.multi.models[i].state_dict())


def train_unified(
    jobs: list[JobSpec],
    seeds: list[int] | None = None,
    *,
    features: Features | None = None,
    fused: bool = True,
    on_bucket: Callable[[Any], None] | None = None,
) -> Run:
    """Run ``jobs`` as the dispatcher trains one part of a group, observing and
    not altering: its units (one per bucket), its trainer, ``train_together``.

    ``fused`` takes the optimizer path of a GPU. ``on_bucket`` is called with each
    ``_BucketState`` once it is built, before any step.
    """
    seeds = seeds or [11 * (i + 1) for i in range(len(jobs))]
    run = Run()
    order = {j.job_id: i for i, j in enumerate(jobs)}
    slots: dict[int, tuple[State, State, int, bool]] = {}
    initial: dict[str, State] = {}

    build = unified.BucketBuilder.build

    def observed_build(builder: Any) -> Any:
        bucket = build(builder)
        run.buckets += 1
        run.optimizers.append(bucket.opt_fused)
        for member, state in zip(bucket.jobs, _states(bucket)):
            initial[member.job_id] = state
        if on_bucket is not None:
            on_bucket(bucket)
        return bucket

    finalize = unified._finalize

    def observed_finalize(trainer: Any, states: Any, *args: Any, **kwargs: Any) -> Any:
        for bucket in states:
            run.compiled.append(bucket.multi._compiled)
            if bucket.scaler is not None:
                run.scales.append(bucket.scaler.get_scale())
            for i, (member, state) in enumerate(zip(bucket.jobs, _states(bucket))):
                slots[order[member.job_id]] = (
                    initial[member.job_id],
                    state,
                    bucket.seeds[0] if bucket.shared_loader else bucket.seeds[i],
                    member.drop_last,
                )
        return finalize(trainer, states, *args, **kwargs)

    def counted(owner: Any, name: str, into: Counter[str]) -> Any:
        original = getattr(owner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            into[name] += 1
            return original(*args, **kwargs)

        return patch.object(owner, name, call)

    with ExitStack() as stack:
        _environment(stack, fused=fused, dtype=_dtype(jobs[0]))
        stack.enter_context(
            patch.object(unified.BucketBuilder, "build", observed_build)
        )
        stack.enter_context(patch.object(unified, "_finalize", observed_finalize))
        for loop in ("_lockstep_epoch", "_step_bucket"):
            stack.enter_context(counted(unified, loop, run.loops))
        for kernel in ("_fused_sgd_", "_fused_adam_", "_fused_adamw_"):
            stack.enter_context(counted(torch, kernel, run.kernels))
        seed_of = {j.job_id: seed for j, seed in zip(jobs, seeds, strict=True)}
        units = [
            Unit(tuple(b), tuple(seed_of[j.job_id] for j in b))
            for b in unified.group_by_homogeneity(jobs)
        ]
        trainer = unified.UnifiedModelTrainer(
            UnitOptions(num_workers=0),
            features=unified._as_run(features, bool(jobs[0].compile)),
        )
        unified.train_together(trainer, units, first_seed=seeds[0])

    for i in range(len(jobs)):
        first, last, loader_seed, drop_last = slots[i]
        run.initial.append(first)
        run.final.append(last)
        run.loader_seeds.append(loader_seed)
        run.drop_last.append(drop_last)
    return run


def train_alone(spec: JobSpec, run: Run, i: int, *, fused: bool = True) -> State:
    """Train member ``i`` of ``run`` by itself: same start, same batches. Never
    compiled, so a compiled run is compared with what the model says."""
    with ExitStack() as stack:
        _environment(stack, fused=fused, dtype=_dtype(spec))
        alone = replace(spec, compile=False, drop_last=run.drop_last[i])
        trainer = Trainer(UnitOptions(num_workers=0))
        state = cast(JobState, trainer.setup(Unit((alone,), (run.loader_seeds[i],))))
        net = state.model
        net.load_state_dict(run.initial[i])
        trainer.train_epochs(state)
        return _copy(net.state_dict())


def is_statistic(name: str) -> bool:
    """BatchNorm's running statistics, which the unified model computes in float32."""
    return "running_" in name


def distance(a: State, b: State, *, statistics: bool = False) -> float:
    """The largest difference between two states, in the weights or the statistics."""
    return max(
        (
            (a[name] - b[name]).abs().max().item()
            for name in b
            if b[name].is_floating_point() and is_statistic(name) == statistics
        ),
        default=0.0,
    )


def relative_distance(a: State, b: State, start: State) -> float:
    """How far ``a`` ended from ``b``, over how far ``b`` went from ``start``."""

    def norm(x: State, y: State) -> float:
        names = [n for n in y if y[n].is_floating_point() and not is_statistic(n)]
        return sum((x[n] - y[n]).pow(2).sum().item() for n in names) ** 0.5

    return norm(a, b) / norm(b, start)


def assert_trained_alone(run: Run, jobs: list[JobSpec], *, fused: bool = True) -> None:
    """Every member ended where it would have by itself, and did move."""
    for i, spec in enumerate(jobs):
        alone = train_alone(spec, run, i, fused=fused)
        if spec.amp:
            # float16 alone moves one of these models up to 7 % away from its own
            # float32 run, and the bucket rounds in another order. Two different
            # members end 96 % apart or more.
            off = relative_distance(run.final[i], alone, run.initial[i])
            assert off < 0.25, spec.job_id
            assert distance(run.final[i], alone, statistics=True) < 0.05, spec.job_id
            continue
        assert distance(run.final[i], alone) < 1e-8, spec.job_id
        assert distance(run.final[i], alone, statistics=True) < 1e-6, spec.job_id
        assert distance(run.final[i], run.initial[i]) > 1e-3, spec.job_id
