"""CPU-testable parts of strategies.unified_model.

The vmap kernels and CUDA graphs need a device, but the decisions around them
do not: which jobs may share a fused forward, what the ablation flags encode,
how the loss reduces, and which norm layers get replaced before vmap sees them.

Two of the three bugs this executor shipped with lived exactly here — BatchNorm
running stats frozen under AMP, and a fused loss that changed the reduction —
and neither raised anything. They showed up as accuracy, which is why these
are worth pinning.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from fugue.helpers.splitting import SplitSpec
from fugue.helpers.tasks import get_task
from fugue.strategies.unified_model import (
    Float32BatchNorm1d,
    Float32BatchNorm2d,
    Float32LayerNorm,
    _homogeneity_key,
    _make_vmap_safe_norms,
    group_by_homogeneity,
)
from fugue.training.trainer import JobSpec, job_result


def _ops(task: str):
    """The task's K-sub-model kernels (what the unified model's steps call)."""
    return get_task(task).stacked_ops()


def _job(**over) -> JobSpec:
    base = dict(
        job_id="j",
        exp_id="exp01",
        dataset="cifar10",
        model="resnet18",
        batch_size=64,
        epochs=1,
        lr=0.01,
        amp=False,
        split=SplitSpec(kind="fixed"),
    )
    base.update(over)
    return JobSpec(**base)  # type: ignore[arg-type]


# ── Switches ─────────────────────────────────────────────────────────────────


def _effective(compile: bool = False, **features: bool) -> str:
    from fugue.core.options import RunOptions

    return RunOptions(
        executor="unified_model", compile=compile, features=features
    ).features_csv


def test_every_extension_is_on_by_default() -> None:
    assert _effective() == "vf:1,s:1,fl:1"


def test_the_paper_equivalent_baseline_has_nothing_on() -> None:
    assert _effective(vf=False, s=False, fl=False) == "vf:0,s:0,fl:0"


def test_csv_string_is_the_key_the_ablation_matches_on() -> None:
    """The thesis's ablation figure selects each configuration by this exact
    string; changing the format or the order silently empties the figure."""
    assert _effective(vf=True, s=True, fl=False) == "vf:1,s:1,fl:0"
    assert _effective(vf=True, s=False, fl=False) == "vf:1,s:0,fl:0"


def test_a_compiled_run_records_streams_off() -> None:
    """Streams and CUDA Graph capture are exclusive; the signature says what
    ran, which is the string --resume looks for."""
    assert _effective(compile=True) == "vf:1,s:0,fl:1"
    assert _effective(compile=True, fl=False) == "vf:1,s:0,fl:0"


def test_the_trainer_reads_the_switches_by_key() -> None:
    from fugue.core.options import RunOptions

    opts = RunOptions(executor="unified_model", features={"fl": False})
    assert opts.enabled("vf", "s")
    assert not opts.enabled("fl")
    assert opts.any_enabled("fl", "vf")
    with pytest.raises(ValueError, match="unknown feature 'bogus'"):
        opts.enabled("bogus")


# ── Bucketing ────────────────────────────────────────────────────────────────


def test_identical_jobs_share_one_bucket() -> None:
    assert len(group_by_homogeneity([_job(), _job()])) == 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("dataset", "mnist"),
        ("model", "resnet50"),
        ("batch_size", 128),
        ("amp", True),
        ("optimizer", "sgd"),
        ("grad_clip", 0.5),
    ],
)
def test_a_structural_difference_splits_the_bucket(field: str, value) -> None:
    """These fields change the fused forward's shape or kernels, so jobs that
    differ in them cannot share one MultiModel."""
    jobs = [_job(), _job(**{field: value})]
    assert len(group_by_homogeneity(jobs)) == 2


@pytest.mark.parametrize(
    "field, value",
    [("lr", 0.5), ("epochs", 9), ("split", SplitSpec(kind="holdout", seed=7))],
)
def test_the_fields_cv_and_hpo_vary_stay_in_one_bucket(field: str, value) -> None:
    """Varying lr is the whole point of an HPO sweep; if it split the bucket
    there would be nothing left to vectorise."""
    jobs = [_job(), _job(**{field: value})]
    assert len(group_by_homogeneity(jobs)) == 1


def test_bucket_order_follows_first_appearance() -> None:
    """Downstream seed bookkeeping indexes jobs by position."""
    jobs = [_job(model="a"), _job(model="b"), _job(model="a")]
    buckets = group_by_homogeneity(jobs)
    assert [b[0].model for b in buckets] == ["a", "b"]
    assert len(buckets[0]) == 2


def test_homogeneity_key_ignores_what_may_differ() -> None:
    assert _homogeneity_key(_job(lr=0.1)) == _homogeneity_key(_job(lr=0.9))


def test_no_jobs_means_no_buckets() -> None:
    assert group_by_homogeneity([]) == []


# ── Loss reduction ───────────────────────────────────────────────────────────


def test_classification_loss_sums_over_sub_models() -> None:
    """Each sub-model contributes its own mean over the batch; the bucket loss
    is their sum, so a gradient step moves every sub-model by its own error."""
    torch.manual_seed(0)
    K, B, C = 3, 4, 5
    yp = torch.randn(K, B, C)
    y = torch.randint(0, C, (B,))

    expected = sum(
        nn.functional.cross_entropy(yp[i], y, reduction="mean") for i in range(K)
    )
    assert _ops("classification").lockstep_loss(yp, y) == pytest.approx(
        float(expected), rel=1e-5
    )


def test_regression_loss_sums_per_model_mse() -> None:
    yp = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # (K=2, B=2)
    y = torch.tensor([1.0, 1.0])
    # model 0: mean(0, 1) = 0.5 ; model 1: mean(4, 9) = 6.5
    assert _ops("regression").lockstep_loss(yp, y) == pytest.approx(7.0)


def test_loss_is_a_scalar_that_can_be_backpropagated() -> None:
    yp = torch.randn(2, 3, 4, requires_grad=True)
    y = torch.randint(0, 4, (3,))
    loss = _ops("classification").lockstep_loss(yp, y)
    assert loss.ndim == 0
    loss.backward()
    assert yp.grad is not None
    assert (yp.grad.abs().sum(dim=(1, 2)) > 0).all()  # every sub-model got one


# ── vmap-safe norms ──────────────────────────────────────────────────────────


def test_batchnorm_is_replaced_by_the_float32_variant() -> None:
    """Under AMP the stock kernel casts the running buffers, so the in-place
    update is lost and the stats stay frozen at (0, 1). Every eval-mode
    forward then normalises with garbage — the symptom was chance accuracy."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
    _make_vmap_safe_norms(model)
    assert isinstance(model[1], Float32BatchNorm2d)


def test_replacement_reaches_nested_modules() -> None:
    model = nn.Sequential(nn.Sequential(nn.BatchNorm1d(4)))
    _make_vmap_safe_norms(model)
    assert isinstance(cast(nn.Sequential, model[0])[0], Float32BatchNorm1d)


def test_layernorm_is_replaced_too() -> None:
    model = nn.Sequential(nn.LayerNorm(4))
    _make_vmap_safe_norms(model)
    assert isinstance(model[0], Float32LayerNorm)


def test_groupnorm_is_left_alone() -> None:
    """Its functional kernel respects Python-level dtype casts already."""
    model = nn.Sequential(nn.GroupNorm(2, 4))
    _make_vmap_safe_norms(model)
    assert isinstance(model[0], nn.GroupNorm)


def test_replacement_is_idempotent() -> None:
    model = nn.Sequential(nn.BatchNorm2d(4))
    _make_vmap_safe_norms(model)
    first = model[0]
    _make_vmap_safe_norms(model)
    assert model[0] is first


def test_replacement_preserves_learned_parameters() -> None:
    bn = nn.BatchNorm2d(4)
    assert bn.running_mean is not None  # track_running_stats, on by default
    with torch.no_grad():
        bn.weight.fill_(2.0)
        bn.bias.fill_(0.5)
        bn.running_mean.fill_(1.5)
    model = nn.Sequential(bn)
    _make_vmap_safe_norms(model)
    # Sequential.__getitem__ is typed as Module, so every buffer read off it is
    # `Tensor | Module`. Naming the replacement once says what it is.
    replaced = cast(Float32BatchNorm2d, model[0])
    assert replaced.running_mean is not None
    assert torch.allclose(replaced.weight, torch.full((4,), 2.0))
    assert torch.allclose(replaced.bias, torch.full((4,), 0.5))
    assert torch.allclose(replaced.running_mean, torch.full((4,), 1.5))


def test_running_stats_move_in_train_mode() -> None:
    """The regression guard for the frozen-stats bug: after a training forward
    the buffers must no longer be at their (0, 1) initialisation."""
    model = nn.Sequential(nn.BatchNorm2d(3))
    _make_vmap_safe_norms(model)
    model.train()
    model(torch.randn(8, 3, 5, 5) * 4 + 10)
    replaced = cast(Float32BatchNorm2d, model[0])
    # Asserted rather than assumed: torch types these as optional, and a
    # replacement that dropped them would otherwise fail here as a None
    # comparison instead of saying the buffers went missing.
    assert replaced.running_mean is not None and replaced.running_var is not None
    assert not torch.allclose(replaced.running_mean, torch.zeros(3))
    assert not torch.allclose(replaced.running_var, torch.ones(3))


# ── Result schema ────────────────────────────────────────────────────────────


def test_job_result_matches_the_schema_the_csv_expects() -> None:
    """RunRecord writes the same columns whatever the executor, so this
    dict is built in one place for all of them."""
    result = job_result(
        _job(),
        pid=1,
        train_metrics={"loss": 0.5, "acc": 0.9},
        val_metrics={"loss": 0.6, "acc": 0.8},
        measured={"total_time_s": 12.0},
        total_samples=1000,
        env={"gpu_name": "NVIDIA L4"},
        seed=42,
    )
    assert result["job_id"] == "j"
    assert result["seed"] == 42
    assert result["total_time_s"] == 12.0
    assert result["config"]["model"] == "resnet18"
    assert result["env"]["gpu_name"] == "NVIDIA L4"


def test_job_result_reports_no_per_job_gpu_stats() -> None:
    """The unified executor monitors the device at group level, so per-job GPU
    figures are None rather than a plausible-looking zero."""
    result = job_result(
        _job(),
        pid=1,
        train_metrics={"loss": 0.1, "acc": 1.0},
        val_metrics={"loss": 0.1, "acc": 1.0},
        measured={"total_time_s": 1.0},
        total_samples=1,
        env={},
        seed=0,
    )
    assert result["gpu_util_mean"] is None
    assert result["vram_peak_mb"] is None


def test_a_callback_column_cannot_overwrite_a_base_one() -> None:
    kwargs: dict[str, Any] = dict(
        pid=1,
        train_metrics={},
        val_metrics={},
        total_samples=1,
        env={},
        seed=42,
    )
    row = job_result(_job(), measured={"total_time_s": 1.0, "mine": 3}, **kwargs)
    assert row["mine"] == 3
    with pytest.raises(ValueError, match="seed"):
        job_result(_job(), measured={"total_time_s": 1.0, "seed": 7}, **kwargs)
