"""``Strategy.plan(jobs, budget)``: one layout per strategy, over a stated budget.

The figures below are what the estimator returned before ``plan()`` existed,
for the same profile and budgets: moving the arithmetic must not move a single
layout. No GPU and nothing read from the machine: every budget is stated.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

import fugue.profiling.sim_layouts as sim
from fugue.helpers.layout import Budget, HardwareBudget, Layout
from fugue.helpers.splitting import SplitSpec
from fugue.strategies import STRATEGIES, build_strategy, prepare_gpu, release_gpu
from fugue.strategies import catalog as reg

PROFILE = {
    "vram_mb": 229.0,
    "ram_mb": 1318.0,
    "ram_mb_marginal": 1286.0,
    "ram_mb_compiled": 1781.0,
    "ram_mb_ray": 1400.0,
    "ram_mb_ray_marginal": 1300.0,
    "vram_process_mb": 140.0,
    "vram_process_compiled_mb": 300.0,
}
HOST = {"ram_worker_mb": 200.0, "ram_ray_head_mb": 400.0}
BOXES = {
    "box": HardwareBudget(cpus=8, ram_mb=26500, vram_mb=15000),
    "small": HardwareBudget(cpus=8, ram_mb=4000, vram_mb=15000),
    "tightvram": HardwareBudget(cpus=4, ram_mb=64000, vram_mb=1500),
    "cpu32": HardwareBudget(cpus=32, ram_mb=128000, vram_mb=24000),
}


def _plan(box: str, executor: str, jobs) -> tuple[int, int]:
    budget = Budget(BOXES[box], profiles={"m__d": PROFILE}, host=HOST)
    layout = sim.plan_for(executor, jobs, budget)
    assert layout.estimated
    return layout.units, layout.workers


@pytest.mark.parametrize(
    "box, executor, K, compiled, expected",
    [
        ("box", "mp", 9, False, (9, 2)),
        ("box", "ray", 9, False, (9, 2)),
        ("box", "unified_model", 9, False, (9, 8)),
        ("tightvram", "mp", 9, False, (3, 4)),
        ("tightvram", "ray", 9, False, (3, 4)),
        ("tightvram", "unified_model", 9, False, (5, 4)),
        ("small", "mp", 64, False, (2, 1)),
        ("small", "mp", 64, True, (2, 0)),
        ("small", "ray", 64, True, (1, 4)),
        ("small", "unified_model", 64, False, (61, 6)),
        ("small", "unified_model", 64, True, (60, 5)),
        ("cpu32", "mp", 64, False, (61, 1)),
        ("cpu32", "ray", 64, True, (43, 1)),
        ("cpu32", "unified_model", 64, False, (64, 32)),
    ],
)
def test_the_layout_is_the_one_the_old_estimator_gave(
    box: str, executor: str, K: int, compiled: bool, expected: tuple[int, int]
) -> None:
    jobs = [dataclasses.replace(j, compile=compiled) for j in sim.pair_jobs("m__d", K)]
    assert _plan(box, executor, jobs) == expected


def test_the_unified_model_plans_one_loader_per_fold() -> None:
    folds = [
        dataclasses.replace(j, split=SplitSpec(kind="kfold", split_id=i, k=9))
        for i, j in enumerate(sim.pair_jobs("m__d", 9))
    ]
    assert _plan("box", "unified_model", folds) == (9, 3)
    assert _plan("tightvram", "unified_model", folds) == (5, 3)


def test_the_unified_model_plans_its_buckets() -> None:
    """Two batch sizes, two buckets with one shared loader each."""
    jobs = [
        dataclasses.replace(j, batch_size=32 if i < 4 else 64)
        for i, j in enumerate(sim.pair_jobs("m__d", 9))
    ]
    assert _plan("box", "unified_model", jobs) == (9, 8)
    assert _plan("tightvram", "unified_model", jobs) == (5, 4)


def test_sequential_plans_one_unit() -> None:
    layout = build_strategy("seq").plan(sim.pair_jobs("m__d", 4), Budget(BOXES["box"]))
    assert layout.units == 1


def test_an_unprofiled_pair_is_planned_all_at_once() -> None:
    budget = Budget(BOXES["box"], profiles={}, host=HOST)
    layout = sim.plan_for("mp", sim.pair_jobs("m__d", 7), budget)
    assert (layout.units, layout.estimated, layout.missing) == (
        7,
        False,
        ("m__d (not profiled)",),
    )


# ── Simulate asks the catalog, not a list of names ───────────────────────────


@pytest.fixture
def scratch_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reg.STRATEGIES, "_entries", dict(reg.STRATEGIES._entries))


def test_a_plugin_parallel_strategy_is_simulated(scratch_catalog: None) -> None:
    from fugue.strategies.base import Strategy

    class HalfImpl(Strategy):
        """Runs half the jobs at once, whatever the budget."""

        def plan(self, jobs, budget, *, verbose=True):
            return Layout(units=max(1, len(jobs) // 2), workers=0)

    @reg.register_strategy
    class Half(reg.Strategy):
        slug = "half_for_test"
        label = "Half"
        parallel = True
        implementation = HalfImpl
        trainer = "fugue.strategies.sequential:SequentialTrainer"

    rows = sim.compare(
        {sim.HOST_KEY: HOST, "resnet18__cifar10": PROFILE},
        None,
        hardware=BOXES["box"],
        registry={
            "X01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "committee_size": 6,
            }
        },
    )
    half = [row for row in rows if row["executor"] == "half_for_test"]
    assert half and all(row["now"].units == 3 for row in half)


def test_simulate_names_no_strategy() -> None:
    source = inspect.getsource(sim)
    for slug in STRATEGIES.names():
        assert f'"{slug}"' not in source, slug


# ── Declared teardown ────────────────────────────────────────────────────────


def test_release_gpu_runs_every_declared_teardown(scratch_catalog: None) -> None:
    calls: list[tuple[int, str | None]] = []

    @reg.register_strategy
    class Owning(reg.Strategy):
        slug = "owning_for_test"
        label = "Owning"
        implementation = "fugue.strategies.sequential:SequentialStrategy"
        trainer = "fugue.strategies.sequential:SequentialTrainer"
        prepare = staticmethod(lambda gpu: f"state of {gpu}")
        teardown = staticmethod(lambda gpu, state: calls.append((gpu, state)))

    for slug, strategy in list(reg.STRATEGIES.items()):
        if slug != "owning_for_test" and (strategy.teardown or strategy.prepare):
            reg.STRATEGIES._entries[slug] = type(
                strategy.__name__, (strategy,), {"teardown": "", "prepare": ""}
            )
    states = prepare_gpu(1)
    assert states == {"owning_for_test": "state of 1"}
    release_gpu(1, states)
    assert calls == [(1, "state of 1")]


def test_mps_declares_its_teardown() -> None:
    from fugue.helpers.registry import resolve
    from fugue.strategies import mps

    assert resolve(reg.get_strategy("mp").teardown) is mps.release_gpu
    assert resolve(reg.get_strategy("mp").prepare) is mps.gpu_state


def test_the_campaign_releases_through_the_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fugue.core import campaign
    from fugue.strategies import catalog

    seen: list[int] = []
    monkeypatch.setattr(catalog, "release_gpu", lambda gpu, mode: seen.append(gpu))
    campaign._release_gpu(2, None)
    assert seen == [2]


# ── The workload is an argument ──────────────────────────────────────────────


def test_the_workload_reaches_execute_through_the_run(monkeypatch) -> None:
    """Passed with the group, not stamped on the strategy beforehand (Ray
    schedules the trials of a search apart)."""
    from fugue.strategies.base import GroupClock, RunContext, Strategy, run_group

    monkeypatch.setattr(GroupClock, "__init__", lambda self, gpu_index: None)
    monkeypatch.setattr(GroupClock, "start", lambda self: None)
    monkeypatch.setattr(GroupClock, "stop", lambda self: 0.0)
    monkeypatch.setattr(GroupClock, "summary", lambda self: {})
    monkeypatch.setattr(GroupClock, "T_group", 0.0, raising=False)
    seen: list[object] = []

    class Probe(Strategy):
        slug = "seq"

        def plan(self, jobs, budget, *, verbose=True):
            return Layout(units=1, workers=0)

        def budget(self, gpu_index):
            return None

        def execute(self, units, run: RunContext):
            seen.append(run.workload)
            return [{"job_id": u.job.job_id} for u in units]

    workload = object()
    run_group(Probe(), sim.pair_jobs("m__d", 1), 0, 0, workload=workload)  # type: ignore[arg-type]
    assert seen == [workload]
