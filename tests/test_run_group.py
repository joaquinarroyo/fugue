"""The framework's sequence around a strategy's ``execute`` (``run_group``).

A fake strategy records the order of what happens to it; the device monitor is
stubbed, so these run anywhere.
"""

from __future__ import annotations

import functools
import os
import time
from pathlib import Path
from typing import Any

import pytest

from fugue.helpers.layout import Layout
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.base import RunContext, Strategy, run_group
from fugue.training.trainer import JobSpec, Unit


def _job(i: int) -> JobSpec:
    return JobSpec(
        job_id=f"j{i}",
        exp_id="X",
        model="mlp",
        dataset="mnist",
        lr=0.01,
        batch_size=16,
        epochs=1,
        split=SplitSpec(kind="fixed"),
    )


@pytest.fixture
def events(stub_group_clock: list[str]) -> list[str]:
    return stub_group_clock


class Fake(Strategy):
    slug = "seq"

    def __init__(
        self, log: list[str], *, plan_in_start: bool = False, fail: bool = False
    ):
        super().__init__()
        self.log, self.plan_in_start, self.fail = log, plan_in_start, fail

    def budget(self, gpu_index: int) -> Any:
        return None

    def plan(self, jobs: list[JobSpec], budget: Any, *, verbose: bool = True) -> Layout:
        self.log.append("plan")
        return Layout(2, 3)

    def start(self, run: RunContext) -> None:
        self.log.append("start")
        if self.plan_in_start:
            run.plan()
            self.log.append("after plan in start")

    def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
        self.log.append("execute")
        if self.fail:
            raise RuntimeError("boom")
        return [{"job_id": u.job.job_id, "total_samples": 10} for u in units]

    def stop(self, run: RunContext) -> None:
        self.log.append("stop")


def test_the_sequence_is_start_plan_clock_execute_clock_stop(events: list[str]) -> None:
    run_group(Fake(events), [_job(0), _job(1)], 0, 7)
    assert events == ["start", "plan", "clock.start", "execute", "clock.stop", "stop"]


def test_a_plan_asked_for_in_start_is_the_one_used(events: list[str]) -> None:
    run_group(Fake(events, plan_in_start=True), [_job(0)], 0, 7)
    assert events.count("plan") == 1
    assert events.index("plan") < events.index("after plan in start")
    assert events.index("after plan in start") < events.index("clock.start")


def test_stop_runs_after_the_clock_even_when_execute_raises(events: list[str]) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        run_group(Fake(events, fail=True), [_job(0)], 0, 7)
    assert events[-2:] == ["clock.stop", "stop"]


def test_units_are_one_job_each_seeded_from_the_group_seed(events: list[str]) -> None:
    seen: list[Unit] = []

    class Seeds(Fake):
        def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
            seen.extend(units)
            return [{"job_id": u.job.job_id} for u in units]

    run_group(Seeds(events), [_job(0), _job(1), _job(2)], 0, 40)
    assert [(u.job.job_id, u.seeds) for u in seen] == [
        ("j0", (40,)),
        ("j1", (41,)),
        ("j2", (42,)),
    ]


def test_the_group_row_records_the_planned_workers(events: list[str]) -> None:
    _, group = run_group(Fake(events), [_job(0), _job(1)], 0, 7)
    assert group["num_workers"] == 3
    assert group["K"] == 2


def test_stop_runs_when_start_raises_halfway(events: list[str]) -> None:
    """A strategy that brought something up before failing in start() gets
    stop() to take it down."""

    class HalfStarted(Fake):
        def start(self, run: RunContext) -> None:
            self.log.append("daemon up")
            raise RuntimeError("start failed")

    with pytest.raises(RuntimeError, match="start failed"):
        run_group(HalfStarted(events), [_job(0)], 0, 7)
    assert events == ["daemon up", "clock.stop", "stop"]


def _spawning_run() -> RunContext:
    run = RunContext(Fake([]), [_job(0), _job(1)], gpu_index=0)
    run._layout = Layout(units=2, workers=0)
    return run


def test_spawn_raises_when_a_child_raises() -> None:
    """The child's error is reported, and the group fails instead of writing a
    row over fewer jobs than it was asked for. ``int("x")`` raises in the
    child's init, before it trains."""
    run = _spawning_run()
    units = [Unit.of(job, i) for i, job in enumerate(run.jobs)]
    with pytest.raises(RuntimeError, match=r"2 of 2 jobs did not complete.*j0"):
        run.spawn(units, init=functools.partial(int, "x"))


def test_spawn_raises_when_a_child_dies_without_reporting() -> None:
    run = _spawning_run()
    units = [Unit.of(job, i) for i, job in enumerate(run.jobs)]
    with pytest.raises(RuntimeError, match="no worker reported"):
        run.spawn(units, init=functools.partial(os._exit, 1))


def _train_as_scripted(marks: Path) -> None:
    """Replace training, in a spawned child, by a job that leaves marks: j0
    ends only once j2 has started, and j2 starts only once j1 has ended."""
    from types import SimpleNamespace

    from fugue.strategies import catalog

    def run(unit: Unit) -> list[dict[str, Any]]:
        job_id = unit.job.job_id
        (marks / f"{job_id}.started").touch()
        if job_id == "j0":
            deadline = time.monotonic() + 60
            while not (marks / "j2.started").exists():
                if time.monotonic() > deadline:
                    raise RuntimeError("j2 waited for the whole batch to end")
                time.sleep(0.05)
        if job_id == "j2" and not (marks / "j1.ended").exists():
            raise RuntimeError("j2 started with no slot free")
        (marks / f"{job_id}.ended").touch()
        return [{"job_id": job_id}]

    strategy = SimpleNamespace(
        load_trainer=lambda: lambda opts: SimpleNamespace(run=run)
    )
    catalog.get_strategy = lambda slug: strategy  # type: ignore[assignment, return-value]


def test_spawn_refills_a_slot_as_soon_as_one_job_ends(tmp_path: Path) -> None:
    """A sliding window, not fixed batches: with two slots, the third job takes
    the place of the first one to end while the other is still training."""
    run = RunContext(Fake([]), [_job(i) for i in range(3)], gpu_index=0)
    run._layout = Layout(units=2, workers=0)
    units = [Unit.of(job, i) for i, job in enumerate(run.jobs)]
    rows = run.spawn(units, init=functools.partial(_train_as_scripted, tmp_path))
    assert sorted(row["job_id"] for row in rows) == ["j0", "j1", "j2"]


def test_a_group_missing_rows_gets_no_group_row(events: list[str]) -> None:
    """Fewer rows than jobs would read as a slow group, not a failed one."""

    class Short(Fake):
        def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
            return []

    with pytest.raises(RuntimeError, match="2 jobs ran and 0 rows"):
        run_group(Short(events), [_job(0), _job(1)], 0, 7)


def test_parallel_follows_a_subclass_s_own_baseline() -> None:
    from fugue.strategies import catalog

    class Fast(catalog.Sequential):
        baseline = False

    class Solo(catalog.MPS):
        baseline = True

    class Pinned(catalog.Sequential):
        baseline = False
        parallel = False

    class PinnedChild(Pinned):
        pass

    assert catalog.Sequential.parallel is False
    assert catalog.MPS.parallel is True
    assert Fast.parallel is True
    assert Solo.parallel is False
    assert Pinned.parallel is False
    assert PinnedChild.parallel is False


def test_a_failed_multi_job_unit_names_every_job() -> None:
    import queue

    from fugue.strategies.base import _spawned_unit

    def boom() -> None:
        raise RuntimeError("init failed")

    q: queue.Queue[Any] = queue.Queue()
    unit = Unit((_job(0), _job(1)), (0, 1))
    _spawned_unit("seq", unit, None, boom, q)  # type: ignore[arg-type]
    tag, payload = q.get_nowait()
    assert tag == "err"
    assert payload["job_id"] == "j0,j1"
