"""The estimator decides from a complete profile, or not at all.

Concurrency comes from, in order: what the user declares, the estimate from a
profile that is complete for the executor, or every unit at once. Nothing
about a job is measured at run time, and no constant stands in for a field the
profile lacks. These tests use fake profiles and a stated hardware budget, so
they need no GPU.
"""

from __future__ import annotations

import dataclasses

import pytest

from fugue.helpers.layout import (
    Budget,
    HardwareBudget,
    Layout,
    ProfileBudget,
    plan_units,
)
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.base import run_group
from fugue.strategies.mps import MPSStrategy
from fugue.strategies.ray import RayStrategy
from fugue.strategies.unified_model import (
    UnifiedLayout,
    UnifiedModelStrategy,
    split_to_fit,
)
from fugue.training.trainer import JobSpec

#: A profile as measured before the process fields existed.
OLD = {"vram_mb": 1000.0, "ram_mb": 1000.0, "ram_mb_marginal": 800.0}
#: The same pair, re-profiled.
NEW = {
    **OLD,
    "vram_process_mb": 140.0,
    "vram_process_compiled_mb": 300.0,
}
HOST = {"ram_worker_mb": 200.0, "ram_ray_head_mb": 400.0}

#: Plenty of RAM and cores: VRAM is the only limit that binds.
BOX = HardwareBudget(cpus=8, ram_mb=1_000_000, vram_mb=10_000)


def _jobs(k: int) -> list[JobSpec]:
    return [
        JobSpec(
            job_id=f"j{i}",
            exp_id="exp01",
            dataset="cifar10",
            model="resnet18",
            batch_size=64,
            epochs=1,
            lr=0.01,
            split=SplitSpec(kind="fixed"),
        )
        for i in range(k)
    ]


def _budget(process_vram_mb: float) -> ProfileBudget:
    return ProfileBudget(
        vram_mb=1000.0,
        process_vram_mb=process_vram_mb,
        ram_mb=1000.0,
        ram_marginal_mb=None,
        worker_ram_mb=200.0,
    )


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch):
    def install(profile: dict | None, host: dict) -> None:
        profiles = {} if profile is None else {"resnet18__cifar10": profile}
        monkeypatch.setattr(Registries, "_profiles", profiles, raising=False)
        monkeypatch.setattr(Registries, "_host_profile", host, raising=False)

    return install


# ── Completeness: one explicit check per executor ────────────────────────────


def test_every_built_in_executor_reads_the_generic_process_field() -> None:
    """MPS too: nothing is measured under MPS, its clients are charged as
    processes with their own context."""
    for cls in (MPSStrategy, RayStrategy, UnifiedModelStrategy):
        assert cls.process_field(False) == "vram_process_mb", cls
        assert cls.process_field(True) == "vram_process_compiled_mb", cls


def test_a_complete_profile_misses_nothing() -> None:
    for cls in (MPSStrategy, RayStrategy, UnifiedModelStrategy):
        assert cls.missing_profile_fields({"p": NEW}, HOST) == [], cls


def test_an_old_profile_is_incomplete_and_says_what_it_lacks() -> None:
    assert MPSStrategy.missing_profile_fields({"p": OLD}, {}) == [
        "p.vram_process_mb",
        "_host.ram_worker_mb",
    ]
    assert RayStrategy.missing_profile_fields({"p": OLD}, {}) == [
        "p.vram_process_mb",
        "_host.ram_worker_mb",
        "_host.ram_ray_head_mb",
    ]
    assert UnifiedModelStrategy.missing_profile_fields({"p": OLD}, {}) == [
        "p.vram_process_mb",
        "_host.ram_worker_mb",
    ]


def test_a_compiled_run_needs_the_compiled_field_only() -> None:
    eager_only = {k: v for k, v in NEW.items() if "compiled" not in k}
    for cls in (MPSStrategy, RayStrategy, UnifiedModelStrategy):
        assert not cls.missing_profile_fields({"p": eager_only}, HOST), cls
        assert cls.missing_profile_fields({"p": eager_only}, HOST, compiled=True)
    assert MPSStrategy.missing_profile_fields(
        {"p": eager_only}, HOST, compiled=True
    ) == ["p.vram_process_compiled_mb"]
    # And a compiled-only profile is incomplete for an eager run.
    no_eager = {k: v for k, v in NEW.items() if k != "vram_process_mb"}
    assert not RayStrategy.missing_profile_fields({"p": no_eager}, HOST, True)
    assert RayStrategy.missing_profile_fields({"p": no_eager}, HOST)


def test_only_ray_needs_its_head_figure() -> None:
    host = {k: v for k, v in HOST.items() if k != "ram_ray_head_mb"}
    assert RayStrategy.missing_profile_fields({"p": NEW}, host) == [
        "_host.ram_ray_head_mb"
    ]
    assert not MPSStrategy.missing_profile_fields({"p": NEW}, host)


def test_an_unmeasured_pair_is_named_as_such() -> None:
    assert MPSStrategy.missing_profile_fields({"p": None}, HOST) == ["p (not profiled)"]


def test_a_strategy_can_override_the_process_hook() -> None:
    """The extension point: a strategy with a measured cost of its own."""

    class Measured(MPSStrategy):
        @classmethod
        def process_field(cls, compiled: bool) -> str:
            return "vram_process_client_mb"

    measured = {**NEW, "vram_process_client_mb": 60.0}
    assert Measured.missing_profile_fields({"p": NEW}, HOST) == [
        "p.vram_process_client_mb"
    ]
    budget = Measured.budget_from_profiles([measured], HOST, compiled=False)
    assert budget.process_vram_mb == 60.0


# ── What a unit costs ────────────────────────────────────────────────────────


def test_mps_and_ray_read_the_same_process_field() -> None:
    mps = MPSStrategy.budget_from_profiles([NEW], HOST, compiled=False)
    ray = RayStrategy.budget_from_profiles([NEW], HOST, compiled=False)
    assert mps.process_vram_mb == ray.process_vram_mb == 140.0
    assert mps.worker_ram_mb == ray.worker_ram_mb == 200.0
    mps_c = MPSStrategy.budget_from_profiles([NEW], HOST, compiled=True)
    ray_c = RayStrategy.budget_from_profiles([NEW], HOST, compiled=True)
    assert mps_c.process_vram_mb == ray_c.process_vram_mb == 300.0


def test_what_the_group_pays_once_is_declared_by_the_executor() -> None:
    """Ray's head in RAM; nothing for MPS (its server is left to the safety
    margin) nor for the unified model."""
    mps = MPSStrategy.budget_from_profiles([NEW], HOST, compiled=False)
    ray = RayStrategy.budget_from_profiles([NEW], HOST, compiled=False)
    unified = UnifiedModelStrategy.budget_from_profiles([NEW], HOST, compiled=False)
    assert (mps.fixed_vram_mb, mps.fixed_ram_mb) == (0.0, 0.0)
    assert (ray.fixed_vram_mb, ray.fixed_ram_mb) == (0.0, 400.0)
    assert (unified.fixed_vram_mb, unified.fixed_ram_mb) == (0.0, 0.0)


def test_fixed_vram_is_subtracted_once_from_the_vram() -> None:
    """The `group_vram_mb` hook: no built-in executor fills it, a strategy with
    a process no job owns (an MPS server, measured) would."""
    budget = ProfileBudget(
        vram_mb=1000.0,
        process_vram_mb=60.0,
        ram_mb=1000.0,
        ram_marginal_mb=None,
        worker_ram_mb=200.0,
        fixed_vram_mb=1520.0,
    )
    # (10000 - 1520) x 0.95 = 8056 -> 8056 / 1060 = 7 clients (8 without it).
    layout = plan_units(budget, BOX, max_jobs=20, num_workers=None, verbose=False)
    assert layout.units == 7


def test_a_process_per_job_pays_its_process_vram_per_unit() -> None:
    # 10000 MB free x 0.95 = 9500. Tensors 1000 + 60 per client: 8 units.
    mps = plan_units(_budget(60.0), BOX, max_jobs=20, num_workers=None, verbose=False)
    assert mps.units == 8
    # Plus 900 per process instead: 9500 / 1900 = 5.
    heavy = plan_units(
        _budget(900.0), BOX, max_jobs=20, num_workers=None, verbose=False
    )
    assert heavy.units == 5


def test_the_unified_model_pays_its_process_vram_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One process for K sub-models: 4 x 1000 + 500 = 4500 MB, not 4 x 1500."""
    fits = HardwareBudget(cpus=8, ram_mb=1_000_000, vram_mb=5000)  # 4750 usable
    pair = {"vram_mb": 1000.0, "ram_mb": 1000.0, "vram_process_mb": 500.0}
    budget = Budget(fits, profiles={"resnet18__cifar10": pair}, host=HOST)
    layout = UnifiedModelStrategy().plan(_jobs(4), budget, verbose=False)
    assert layout.units == 4

    from fugue.helpers import layout as layout_module

    seen: list[dict] = []

    def fake(**kw):
        seen.append(kw)
        return Layout(units=1, workers=2)

    monkeypatch.setattr(layout_module, "optimize_cluster_layout", fake)
    UnifiedModelStrategy().plan(_jobs(4), budget, verbose=False)
    # One unit: the K sub-models' tensors, and one process's own VRAM.
    assert seen[0]["max_jobs"] == 1
    assert seen[0]["vram_mb"] == 4000.0
    assert seen[0]["cost"].process_vram_mb == 500.0


def test_ray_charges_the_profiled_head_once_and_each_whole_actor() -> None:
    """The head comes from `_host`; each actor costs ``ram_mb_ray``, which
    already holds its runtime, so nothing is added per actor."""
    budget = ProfileBudget(
        vram_mb=1.0,
        process_vram_mb=1.0,
        ram_mb=1000.0,
        ram_marginal_mb=None,
        worker_ram_mb=200.0,
        fixed_ram_mb=2000.0,
    )
    box = HardwareBudget(cpus=8, ram_mb=10_000, vram_mb=100_000)
    layout = plan_units(budget, box, max_jobs=20, num_workers=0, verbose=False)
    # (10000 - 2000) x 0.95 = 7600 -> 7 actors of 1000 MB.
    assert layout == Layout(units=7, workers=0)
    capped = plan_units(budget, box, max_jobs=3, num_workers=0, verbose=False)
    assert capped.units == 3


# ── The three paths, in order ────────────────────────────────────────────────


def test_an_incomplete_profile_runs_all_k(
    registry, capsys: pytest.CaptureFixture[str]
) -> None:
    registry(OLD, HOST)
    units = MPSStrategy().plan(_jobs(9), Budget(BOX)).units
    assert units == 9
    out = capsys.readouterr().out
    assert "resnet18__cifar10.vram_process_mb" in out
    assert "without a memory check" in out


def test_a_missing_host_section_runs_all_k(registry) -> None:
    registry(NEW, {})
    units = MPSStrategy().plan(_jobs(9), Budget(BOX)).units
    assert units == 9


def test_the_user_wins_over_the_fallback(registry) -> None:
    registry(OLD, {})
    layout = MPSStrategy(max_parallel=3, num_workers=1).plan(_jobs(9), Budget(BOX))
    units, workers = layout.units, layout.workers
    assert (units, workers) == (3, 1)


def test_the_user_wins_over_the_estimate(
    registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fugue.helpers import layout as layout_module

    registry(NEW, HOST)
    monkeypatch.setattr(
        layout_module, "optimize_cluster_layout", lambda **kw: Layout(2, 4)
    )
    layout = MPSStrategy(max_parallel=7).plan(_jobs(9), Budget(BOX))
    assert (layout.units, layout.workers) == (7, 4)


def test_a_complete_profile_is_estimated(
    registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fugue.helpers import layout as layout_module

    seen: list[dict] = []

    def fake(**kw):
        seen.append(kw)
        return Layout(2, 4)

    registry(NEW, HOST)
    monkeypatch.setattr(layout_module, "optimize_cluster_layout", fake)
    layout = MPSStrategy().plan(_jobs(9), Budget(BOX))
    assert (layout.units, layout.workers) == (2, 4)
    # MPS clients pay the generic per-process cost.
    assert seen[0]["cost"].process_vram_mb == 140.0
    assert seen[0]["cost"].worker_ram_mb == 200.0
    assert seen[0]["max_jobs"] == 9


def test_the_unified_model_falls_back_to_one_process_with_k_sub_models() -> None:
    plan = UnifiedModelStrategy.unprofiled_plan(6, loaders=1, cpus=8)
    assert plan.units == 6
    # The CPU term is for one unit, not six.
    assert plan.workers == 8
    assert MPSStrategy.unprofiled_plan(6, cpus=8).workers < plan.workers


# ── The unified model in parts ───────────────────────────────────────────────


def test_buckets_that_do_not_fit_are_split() -> None:
    """A bucket too big for the card used to go back to the same plan, and OOM."""
    room = {"process_vram_mb": 500.0, "safety": 1.0}
    five = [[1000.0] * 5]
    assert split_to_fit(five, free_vram_mb=5500, **room) is None
    assert split_to_fit(five, free_vram_mb=3600, **room) == [3]
    # Two buckets that fit one at a time are not cut further.
    two = [[1000.0] * 3, [2000.0] * 2]
    assert split_to_fit(two, free_vram_mb=4500, **room) == [3, 2]
    # Not even one fits: it is launched anyway, one by one.
    assert split_to_fit(five, free_vram_mb=600, **room) == [1]
    assert split_to_fit(five, free_vram_mb=None, **room) is None


@pytest.mark.parametrize("free", [20_000.0, 3600.0, 1200.0])
@pytest.mark.parametrize("kind", ["fixed", "kfold"])
def test_the_prediction_is_the_layout_that_runs(
    registry, monkeypatch: pytest.MonkeyPatch, free: float, kind: str
) -> None:
    """``fugue simulate`` asks ``plan``; a live run trains the layout it plans.

    The run used to re-plan inside ``dispatch`` on its own, so the prediction
    and what ran could drift. Now both are ``plan()``: the run's layout, read
    by ``execute``, has to be the one simulate prints.
    """
    from fugue.helpers import hardware
    from fugue.helpers import layout as layout_module

    registry(NEW, HOST)
    box = HardwareBudget(cpus=8, ram_mb=64_000, vram_mb=free)
    monkeypatch.setattr(hardware, "get_free_vram_mb", lambda gpu_index=0: free)
    monkeypatch.setattr(layout_module, "get_available_ram_mb", lambda: box.ram_mb)
    monkeypatch.setattr(layout_module.os, "cpu_count", lambda: box.cpus)
    ran: list[Layout] = []

    def capture(self, units, run):
        ran.append(run.layout)
        return [{"job_id": u.job.job_id} for u in units]

    monkeypatch.setattr(UnifiedModelStrategy, "execute", capture)
    monkeypatch.setattr(UnifiedModelStrategy, "aggregate", lambda self, *a, **k: {})
    jobs = [
        dataclasses.replace(j, split=SplitSpec(kind=kind, split_id=i, k=5))
        for i, j in enumerate(_jobs(5))
    ]
    run_group(UnifiedModelStrategy(), jobs, 0, 0)
    [live] = ran
    assert isinstance(live, UnifiedLayout)
    assert [j for part in live.parts for j in part.jobs] == jobs

    predicted = UnifiedModelStrategy().plan(jobs, Budget(box), verbose=False)
    assert predicted == live
    biggest = max(live.parts, key=lambda p: len(p.jobs))
    assert (predicted.units, predicted.workers) == (len(biggest.jobs), biggest.workers)
