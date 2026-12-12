"""Tests for core.executors helper functions (pure logic, no GPU)."""

from __future__ import annotations

from fugue.core.executors.base import ExecutionStrategy
from fugue.core.executors.ray import RayExecutor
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


# ── _ray_ram ─────────────────────────────────────────────────────────────────


def test_ray_ram_prefers_ray_specific_field() -> None:
    p = {"ram_mb": 800, "ram_mb_ray": 1200}
    assert RayExecutor.ram_first(p, compiled=False) == 1200


def test_ray_ram_falls_back_to_subprocess_profile() -> None:
    p = {"ram_mb": 800}
    assert RayExecutor.ram_first(p, compiled=False) == 800


def test_ray_ram_compiled_chain() -> None:
    # Priority: ram_mb_ray_compiled > ram_mb_compiled > ram_mb
    p = {"ram_mb": 800, "ram_mb_compiled": 1100, "ram_mb_ray_compiled": 1500}
    assert RayExecutor.ram_first(p, compiled=True) == 1500

    p2 = {"ram_mb": 800, "ram_mb_compiled": 1100}
    assert RayExecutor.ram_first(p2, compiled=True) == 1100

    p3 = {"ram_mb": 800}
    assert RayExecutor.ram_first(p3, compiled=True) == 800


# ── _ray_ram_marginal ────────────────────────────────────────────────────────


def test_ray_ram_marginal_returns_value_when_present() -> None:
    p = {"ram_mb_ray_marginal": 500}
    assert RayExecutor.ram_marginal(p, compiled=False) == 500


def test_ray_ram_marginal_returns_none_when_absent() -> None:
    assert RayExecutor.ram_marginal({}, compiled=False) is None


def test_ray_ram_marginal_compiled_always_none() -> None:
    # Compiled Ray actors don't share triton spike → marginal model not applicable
    p = {"ram_mb_ray_marginal": 500}
    assert RayExecutor.ram_marginal(p, compiled=True) is None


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


def test_dataset_case_insensitive() -> None:
    jobs = [_job("resnet18", "CIFAR10"), _job("resnet18", "cifar10")]
    assert ExecutionStrategy._is_heterogeneous(jobs) is False


def test_empty_jobs_returns_false() -> None:
    assert ExecutionStrategy._is_heterogeneous([]) is False
