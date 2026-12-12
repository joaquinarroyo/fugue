"""``--vram-safety`` / ``--ram-safety``: one default, validated, and threaded.

The fraction of free memory the estimator plans for used to be a literal in two
places, with nothing to change it. These tests pin the validation (pure
argparse) and that the value reaches the estimator and the unified model's
fit check, with fakes: no GPU.
"""

from __future__ import annotations

import argparse
import inspect
from typing import Any

import pytest

from fugue.core.executors import base
from fugue.core.executors.base import ExecutionStrategy
from fugue.core.parser import build_parser
from fugue.helpers import hardware
from fugue.helpers.registries import Registries
from fugue.helpers.safety import DEFAULT_SAFETY, safety_fraction
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec


class _Strategy(ExecutionStrategy):
    def execute(self, jobs, gpu_index, seed):  # pragma: no cover - never called
        raise NotImplementedError


def _jobs(k: int) -> list[JobSpec]:
    return [
        JobSpec(
            job_id=f"j{i}",
            exp_id="E01",
            dataset="cifar10",
            model="resnet18",
            batch_size=64,
            epochs=1,
            lr=0.01,
            split=SplitSpec(kind="fixed"),
        )
        for i in range(k)
    ]


@pytest.fixture
def profiled(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = {"vram_mb": 100.0, "ram_mb": 1000.0, "vram_process_mb": 140.0}
    monkeypatch.setattr(
        Registries, "_profiles", {"resnet18__cifar10": profile}, raising=False
    )
    monkeypatch.setattr(
        Registries, "_host_profile", {"ram_worker_mb": 200.0}, raising=False
    )


# ── Validation ───────────────────────────────────────────────────────────────


def test_the_default_is_the_one_constant() -> None:
    args = build_parser().parse_args(["--exp", "E01"])
    assert args.vram_safety == args.ram_safety == DEFAULT_SAFETY
    for fn in (hardware.estimate_max_parallel, hardware.optimize_cluster_layout):
        params = inspect.signature(fn).parameters
        assert params["vram_safety"].default == DEFAULT_SAFETY
        assert params["ram_safety"].default == DEFAULT_SAFETY
    assert (
        inspect.signature(ExecutionStrategy._vram_fits).parameters["safety"].default
        == DEFAULT_SAFETY
    )


@pytest.mark.parametrize("raw", ["1", "0.5", "0.001"])
def test_a_fraction_in_the_half_open_interval_is_accepted(raw: str) -> None:
    args = build_parser().parse_args(
        ["--exp", "E01", "--vram-safety", raw, "--ram-safety", raw]
    )
    assert args.vram_safety == args.ram_safety == float(raw)


@pytest.mark.parametrize("raw", ["0", "-0.1", "1.01", "2", "nan", "abc"])
def test_anything_else_is_refused(raw: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        safety_fraction(raw)
    for flag in ("--vram-safety", "--ram-safety"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--exp", "E01", flag, raw])


def test_simulate_validates_the_same_flags() -> None:
    from fugue.profiling import sim_layouts

    with pytest.raises(SystemExit):
        sim_layouts.main(["--vram-safety", "1.5"])


# ── Threading ────────────────────────────────────────────────────────────────


def test_every_executor_is_built_with_them() -> None:
    from fugue.core.executors import build_executor, executor_slugs

    for slug in executor_slugs():
        executor = build_executor(slug, vram_safety=0.7, ram_safety=0.6)
        assert (executor._vram_safety, executor._ram_safety) == (0.7, 0.6), slug


def test_the_joint_optimiser_gets_them(
    profiled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> dict[str, int]:
        seen.append(kw)
        return {"jobs": 2, "workers": 1}

    monkeypatch.setattr(base, "optimize_cluster_layout", fake)
    _Strategy(vram_safety=0.8, ram_safety=0.7).resolve_layout(_jobs(4), gpu_index=0)
    assert (seen[0]["vram_safety"], seen[0]["ram_safety"]) == (0.8, 0.7)


def test_a_pinned_worker_count_passes_them_to_the_estimate(
    profiled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> int:
        seen.append(kw)
        return 3

    monkeypatch.setattr(base, "estimate_max_parallel", fake)
    _Strategy(num_workers=2, vram_safety=0.8, ram_safety=0.7).resolve_layout(
        _jobs(4), gpu_index=0
    )
    assert (seen[0]["vram_safety"], seen[0]["ram_safety"]) == (0.8, 0.7)


def test_the_estimate_scales_with_the_fraction() -> None:
    def est(vram_safety: float) -> int:
        return hardware.estimate_max_parallel(
            vram_mb=1000,
            ram_mb=10,
            num_workers=0,
            gpu_index=0,
            process_vram_mb=0.0,
            worker_ram_mb=200.0,
            vram_safety=vram_safety,
            verbose=False,
            _cached_ram=1_000_000,
            _cached_vram=10_000,
            _cached_cpus=64,
        )

    assert est(DEFAULT_SAFETY) == 9  # 9500 / 1000
    assert est(0.5) == 5  # 5000 / 1000
    assert est(1.0) == 10


def test_the_fit_check_reads_the_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "get_free_vram_mb", lambda gpu_index=0: 1000.0)
    assert ExecutionStrategy._vram_fits(900, 0)  # 900 <= 950
    assert ExecutionStrategy._vram_fits(900, 0, safety=0.8) is False  # 900 > 800


def test_an_unread_device_is_not_a_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "get_free_vram_mb", lambda gpu_index=0: None)
    assert ExecutionStrategy._vram_fits(900, 0) is None


def test_the_unified_model_fit_check_uses_its_own_fraction() -> None:
    from fugue.core.executors.unified import UnifiedModelExecutor

    src = inspect.getsource(UnifiedModelExecutor.execute)
    assert "safety=self._vram_safety" in src
