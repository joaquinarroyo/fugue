"""Tests for core.executors helper functions (pure logic, no GPU)."""

from __future__ import annotations

from fugue.core.executors.base import ExecutionStrategy
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec


def _job(model: str = "resnet18", dataset: str = "cifar10") -> JobSpec:
    return JobSpec(
        job_id="j",
        exp_id="E01",
        dataset=dataset,
        model=model,
        batch_size=32,
        epochs=1,
        lr=0.01,
        split=SplitSpec(kind="fixed"),
    )


# ── _mps_ram ─────────────────────────────────────────────────────────────────


def test_mps_ram_uses_compiled_when_compile_and_field_present() -> None:
    p = {"ram_mb": 1000, "ram_mb_compiled": 1500}
    assert ExecutionStrategy._mps_ram(p, compile_mode=True) == 1500


def test_mps_ram_falls_back_to_base_when_no_compiled_field() -> None:
    p = {"ram_mb": 1000}
    assert ExecutionStrategy._mps_ram(p, compile_mode=True) == 1000


def test_mps_ram_uses_base_when_compile_off() -> None:
    p = {"ram_mb": 1000, "ram_mb_compiled": 1500}
    assert ExecutionStrategy._mps_ram(p, compile_mode=False) == 1000


# ── _mps_ram_marginal ────────────────────────────────────────────────────────


def test_mps_ram_marginal_returns_value_when_present() -> None:
    p = {"ram_mb": 1000, "ram_mb_marginal": 600}
    assert ExecutionStrategy._mps_ram_marginal(p, compile_mode=False) == 600


def test_mps_ram_marginal_compiled_prefers_compiled_marginal() -> None:
    p = {"ram_mb_marginal": 600, "ram_mb_marginal_compiled": 800}
    assert ExecutionStrategy._mps_ram_marginal(p, compile_mode=True) == 800


def test_mps_ram_marginal_compiled_falls_back_to_uncompiled() -> None:
    p = {"ram_mb_marginal": 600}
    assert ExecutionStrategy._mps_ram_marginal(p, compile_mode=True) == 600


def test_mps_ram_marginal_returns_none_when_absent() -> None:
    assert (
        ExecutionStrategy._mps_ram_marginal({"ram_mb": 1000}, compile_mode=False)
        is None
    )


# ── _ray_ram ─────────────────────────────────────────────────────────────────


def test_ray_ram_prefers_ray_specific_field() -> None:
    p = {"ram_mb": 800, "ram_mb_ray": 1200}
    assert ExecutionStrategy._ray_ram(p, compile_mode=False) == 1200


def test_ray_ram_falls_back_to_subprocess_profile() -> None:
    p = {"ram_mb": 800}
    assert ExecutionStrategy._ray_ram(p, compile_mode=False) == 800


def test_ray_ram_compiled_chain() -> None:
    # Priority: ram_mb_ray_compiled > ram_mb_compiled > ram_mb
    p = {"ram_mb": 800, "ram_mb_compiled": 1100, "ram_mb_ray_compiled": 1500}
    assert ExecutionStrategy._ray_ram(p, compile_mode=True) == 1500

    p2 = {"ram_mb": 800, "ram_mb_compiled": 1100}
    assert ExecutionStrategy._ray_ram(p2, compile_mode=True) == 1100

    p3 = {"ram_mb": 800}
    assert ExecutionStrategy._ray_ram(p3, compile_mode=True) == 800


# ── _ray_ram_marginal ────────────────────────────────────────────────────────


def test_ray_ram_marginal_returns_value_when_present() -> None:
    p = {"ram_mb_ray_marginal": 500}
    assert ExecutionStrategy._ray_ram_marginal(p, compile_mode=False) == 500


def test_ray_ram_marginal_returns_none_when_absent() -> None:
    assert ExecutionStrategy._ray_ram_marginal({}, compile_mode=False) is None


def test_ray_ram_marginal_compiled_always_none() -> None:
    # Compiled Ray actors don't share triton spike → marginal model not applicable
    p = {"ram_mb_ray_marginal": 500}
    assert ExecutionStrategy._ray_ram_marginal(p, compile_mode=True) is None


# ── _is_heterogeneous ────────────────────────────────────────────────────────


def test_homogeneous_jobs_return_false() -> None:
    jobs = [_job("resnet18", "cifar10"), _job("resnet18", "cifar10")]
    assert ExecutionStrategy._is_heterogeneous(jobs) is False


def test_different_models_make_heterogeneous() -> None:
    jobs = [_job("resnet18", "cifar10"), _job("resnet50", "cifar10")]
    assert ExecutionStrategy._is_heterogeneous(jobs) is True


def test_different_datasets_make_heterogeneous() -> None:
    jobs = [_job("resnet18", "cifar10"), _job("resnet18", "cifar100")]
    assert ExecutionStrategy._is_heterogeneous(jobs) is True


def test_model_case_insensitive() -> None:
    jobs = [_job("ResNet18", "cifar10"), _job("resnet18", "cifar10")]
    assert ExecutionStrategy._is_heterogeneous(jobs) is False


def test_empty_jobs_returns_false() -> None:
    assert ExecutionStrategy._is_heterogeneous([]) is False
