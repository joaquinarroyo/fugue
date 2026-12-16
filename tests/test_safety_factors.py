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

from fugue.core.parser import build_parser
from fugue.helpers import layout
from fugue.helpers.layout import Layout
from fugue.helpers.registries import Registries
from fugue.helpers.safety import DEFAULT_SAFETY, safety_fraction
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.base import Dispatcher
from fugue.strategies.unified_model import split_to_fit
from fugue.training.trainer import JobSpec


class _Strategy(Dispatcher):
    def dispatch(self, jobs, gpu_index, seed, *, workload=None):  # pragma: no cover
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
    for cls in (layout.HardwareBudget,):
        params = inspect.signature(cls).parameters
        assert params["vram_safety"].default == DEFAULT_SAFETY
        assert params["ram_safety"].default == DEFAULT_SAFETY
    assert (
        inspect.signature(split_to_fit).parameters["safety"].default == DEFAULT_SAFETY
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
    from fugue.core.options import RunOptions
    from fugue.strategies import build_dispatcher, strategy_slugs

    for slug in strategy_slugs():
        executor = build_dispatcher(slug, RunOptions(vram_safety=0.7, ram_safety=0.6))
        assert (executor._vram_safety, executor._ram_safety) == (0.7, 0.6), slug


def test_the_joint_optimiser_gets_them(
    profiled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> Layout:
        seen.append(kw)
        return Layout(units=2, workers=1)

    monkeypatch.setattr(layout, "optimize_cluster_layout", fake)
    strategy = _Strategy(vram_safety=0.8, ram_safety=0.7)
    strategy.plan(_jobs(4), strategy.budget(0))
    hardware = seen[0]["hardware"]
    assert (hardware.vram_safety, hardware.ram_safety) == (0.8, 0.7)


def test_a_pinned_worker_count_passes_them_to_the_estimate(
    profiled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> int:
        seen.append(kw)
        return 3

    monkeypatch.setattr(layout, "estimate_max_parallel", fake)
    strategy = _Strategy(num_workers=2, vram_safety=0.8, ram_safety=0.7)
    strategy.plan(_jobs(4), strategy.budget(0))
    hardware = seen[0]["hardware"]
    assert (hardware.vram_safety, hardware.ram_safety) == (0.8, 0.7)


def test_the_estimate_scales_with_the_fraction() -> None:
    def est(vram_safety: float) -> int:
        return layout.estimate_max_parallel(
            cost=layout.ProfileBudget(
                vram_mb=1000,
                process_vram_mb=0.0,
                ram_mb=10,
                ram_marginal_mb=None,
                worker_ram_mb=200.0,
            ),
            hardware=layout.HardwareBudget(
                cpus=64, ram_mb=1_000_000, vram_mb=10_000, vram_safety=vram_safety
            ),
            num_workers=0,
            verbose=False,
        )

    assert est(DEFAULT_SAFETY) == 9  # 9500 / 1000
    assert est(0.5) == 5  # 5000 / 1000
    assert est(1.0) == 10


def test_the_fit_check_reads_the_fraction() -> None:
    room = {"process_vram_mb": 100, "free_vram_mb": 1000.0}
    assert split_to_fit([[400, 400]], **room) is None  # 900 <= 950
    assert split_to_fit([[400, 400]], safety=0.8, **room) == [1]  # 900 > 800


def test_the_unified_model_fit_check_uses_its_own_fraction() -> None:
    """The fit check reads the fraction off the budget, which carries the
    dispatcher's own."""
    from fugue.strategies.unified_model import UnifiedModelDispatcher

    src = inspect.getsource(UnifiedModelDispatcher.dispatch)
    assert "safety=budget.hardware.vram_safety" in src
    budget = UnifiedModelDispatcher(vram_safety=0.7, ram_safety=0.6).budget(0)
    assert (budget.hardware.vram_safety, budget.hardware.ram_safety) == (0.7, 0.6)
