"""Members trained together end exactly where each would end trained alone.

This is the claim the unified model rests on, checked on what a campaign runs: see
``tests/unified_run.py``. If a member read another's parameters, gradient, labels or
learning rate, its weights would be off by far more than rounding.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from fugue.core.executors.unified_features import UnifiedModelFeatures
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.stacked_optim import _SlicedStacked
from fugue.helpers.training import JobSpec
from tests.unified_run import (
    LOSS_SCALE,
    assert_trained_alone,
    distance,
    job,
    train_unified,
)

K = 3
FOLDS = [SplitSpec(kind="kfold", split_id=i, k=K) for i in range(K)]
OPTIMIZERS: dict[str, dict[str, Any]] = {
    "sgd": {"momentum": 0.9, "weight_decay": 0.01},
    "adam": {"weight_decay": 0.01},
    "adamw": {},
}
LRS = {
    "sgd": (0.02, 0.05, 0.1),
    "adam": (1e-3, 5e-3, 1e-2),
    "adamw": (1e-3, 5e-3, 1e-2),
}


def _jobs(kind: str, workload: str) -> list[JobSpec]:
    lrs = LRS[kind]
    per_job: dict[str, list[dict[str, Any]]] = {
        "ensemble": [{"lr": lrs[1]}] * K,
        "hpo": [{"lr": lr} for lr in lrs],
        "cv": [{"lr": lrs[1], "split": fold} for fold in FOLDS],
        "uneven_epochs": [{"lr": lr, "epochs": e} for lr, e in zip(lrs, (1, 2, 3))],
        "uneven_epochs_cv": [
            {"lr": lrs[1], "epochs": e, "split": fold}
            for e, fold in zip((3, 1, 2), FOLDS)
        ],
    }
    return [
        job(i, kind, **OPTIMIZERS[kind], **kw) for i, kw in enumerate(per_job[workload])
    ]


#: workload -> (the loop that trains it, whether each member has a param_group).
PATHS = {
    "ensemble": ("_run_lockstep", False),
    "hpo": ("_run_lockstep", True),
    "cv": ("_step_bucket", False),
    "uneven_epochs": ("_step_bucket", True),
    "uneven_epochs_cv": ("_step_bucket", True),
}


@pytest.mark.parametrize("workload", PATHS)
@pytest.mark.parametrize("kind", OPTIMIZERS)
def test_training_together_matches_training_alone(kind: str, workload: str) -> None:
    jobs = _jobs(kind, workload)
    run = train_unified(jobs)

    loop, per_member = PATHS[workload]
    assert set(run.loops) == {loop}
    assert run.buckets == 1
    assert isinstance(run.optimizers[0], _SlicedStacked) == per_member
    assert set(run.kernels) == {f"_fused_{kind}_"}
    assert_trained_alone(run, jobs)


@pytest.mark.parametrize("kind", OPTIMIZERS)
def test_it_also_holds_without_the_fused_kernels(kind: str) -> None:
    jobs = _jobs(kind, "uneven_epochs")
    run = train_unified(jobs, fused=False)
    assert not run.kernels
    assert_trained_alone(run, jobs, fused=False)


@pytest.mark.parametrize(
    "kind, sweep",
    [
        ("sgd", [{}, {"momentum": 0.5}, {"momentum": 0.9, "weight_decay": 0.05}]),
        (
            "adam",
            [{"betas": (0.8, 0.99)}, {"eps": 1e-4}, {"weight_decay": 0.05}],
        ),
        (
            "adamw",
            [{"betas": (0.8, 0.99)}, {"eps": 1e-4}, {"weight_decay": 0.1}],
        ),
    ],
)
def test_every_hyperparameter_stays_with_its_member(
    kind: str, sweep: list[dict[str, Any]]
) -> None:
    jobs = [job(i, kind, lr=LRS[kind][1], **kw) for i, kw in enumerate(sweep)]
    assert_trained_alone(train_unified(jobs), jobs)


@pytest.mark.parametrize("fused_loss", [True, False])
@pytest.mark.parametrize("split", ["shared", "folds"])
@pytest.mark.parametrize("task", ["classification", "regression", "language_modeling"])
def test_every_task_pairs_predictions_with_their_labels(
    task: str, split: str, fused_loss: bool
) -> None:
    """With folds each member has labels of its own; the one-kernel loss and the
    ``K`` separate calls have to train the same models."""
    jobs = [
        job(i, "sgd", task=task, split=FOLDS[i] if split == "folds" else None)
        for i in range(K)
    ]
    features = UnifiedModelFeatures(fused_loss=fused_loss)
    assert_trained_alone(train_unified(jobs, features=features), jobs)


@pytest.mark.parametrize("workload", ["ensemble", "uneven_epochs", "uneven_epochs_cv"])
def test_it_holds_without_vmap(workload: str) -> None:
    """The paper's baseline: one forward and one loss per member."""
    jobs = _jobs("sgd", workload)
    run = train_unified(jobs, features=UnifiedModelFeatures.baseline())
    assert_trained_alone(run, jobs)


@pytest.mark.parametrize("workload", PATHS)
@pytest.mark.parametrize("kind", OPTIMIZERS)
def test_it_holds_under_mixed_precision(kind: str, workload: str) -> None:
    """The bucket casts its stacked parameters and inputs itself, and scales one loss
    for all: none of that exists when a member trains alone."""
    jobs = [replace(j, amp=True) for j in _jobs(kind, workload)]
    run = train_unified(jobs)
    assert run.scales == [LOSS_SCALE]  # it scaled, and nothing overflowed
    assert_trained_alone(run, jobs)


@pytest.mark.parametrize("split", ["shared", "folds"])
@pytest.mark.parametrize("task", ["regression", "language_modeling"])
def test_every_task_holds_under_mixed_precision(task: str, split: str) -> None:
    jobs = [
        job(i, "sgd", task=task, amp=True, split=FOLDS[i] if split == "folds" else None)
        for i in range(K)
    ]
    run = train_unified(jobs)
    assert run.scales == [LOSS_SCALE]
    assert_trained_alone(run, jobs)


def test_a_finished_member_stays_out_of_the_shared_loss_scale() -> None:
    """What the epoch mask is for. The zero lr already keeps the weights still, but a
    gradient that overflowed would skip the step of those still training."""
    jobs = [replace(j, amp=True) for j in _jobs("sgd", "uneven_epochs")]
    largest: list[float] = []

    def watch(bucket: Any) -> None:
        step = bucket.opt_fused.step

        def observed(*args: Any, **kwargs: Any) -> Any:
            grads = [p.grad[0] for p in bucket.multi._vparams.values()]
            largest.append(max(g.abs().max().item() for g in grads))
            return step(*args, **kwargs)

        bucket.opt_fused.step = observed

    train_unified(jobs, on_bucket=watch)
    steps = len(largest) // 3  # budgets of one, two and three epochs
    assert min(largest[:steps]) > 0
    assert largest[steps:] == [0.0] * (2 * steps)


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("workload", ["hpo", "uneven_epochs", "uneven_epochs_cv"])
def test_it_holds_compiled(workload: str, amp: bool) -> None:
    jobs = [replace(j, compile=True, amp=amp) for j in _jobs("sgd", workload)]
    run = train_unified(jobs)
    assert run.compiled == [True]
    assert_trained_alone(run, jobs)


def test_a_bucket_of_one_is_plain_training() -> None:
    jobs = _jobs("adamw", "ensemble")[:1]
    assert_trained_alone(train_unified(jobs), jobs)


def test_clipping_takes_each_members_own_norm() -> None:
    """Only without vmap: a norm over the stacked parameters would couple them."""
    jobs = [replace(j, grad_clip=0.1) for j in _jobs("sgd", "hpo")]
    run = train_unified(jobs, features=UnifiedModelFeatures.baseline())
    assert_trained_alone(run, jobs)


def test_buckets_do_not_mix() -> None:
    """Two optimizers make two buckets, trained in turns."""
    jobs = [
        job(0, "sgd", momentum=0.9),
        job(1, "adamw", lr=1e-3),
        job(2, "sgd", momentum=0.9),
        job(3, "adamw", lr=1e-3),
    ]
    run = train_unified(jobs)
    assert run.buckets == 2
    assert set(run.loops) == {"_step_bucket"}
    assert_trained_alone(run, jobs)


@pytest.mark.parametrize("workload", ["hpo", "cv"])
def test_changing_one_member_leaves_the_others_where_they_were(workload: str) -> None:
    """The hypothesis behind it all: a member's loss depends on its own parameters
    only. Member 1 starts elsewhere and learns at another rate."""
    jobs = _jobs("sgd", workload)
    before = train_unified(jobs, [11, 22, 33])
    changed = [*jobs]
    changed[1] = job(
        1, "sgd", lr=0.2, split=jobs[1].split, momentum=0.5, weight_decay=0.1
    )
    after = train_unified(changed, [11, 99, 33])

    assert distance(after.final[1], before.final[1]) > 1e-2
    for i in (0, 2):
        assert distance(after.final[i], before.final[i]) < 1e-12
        assert distance(after.final[i], before.final[i], statistics=True) < 1e-6


def test_distinct_learning_rates_actually_diverge() -> None:
    """Guards against one lr applied to all K, which was a real failure: every HPO
    trial trained at the first job's rate. Same seed, so only the rate differs."""
    jobs = _jobs("sgd", "hpo")
    run = train_unified(jobs, [11, 11, 11])
    assert distance(run.initial[0], run.initial[2]) == 0.0
    assert distance(run.final[0], run.final[2]) > 1e-2
