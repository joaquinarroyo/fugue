"""Running without a RAM/VRAM profile, and overriding the layout by hand.

A profile makes the concurrency estimate *safe*; it is not what makes the tool
run. With no profile the executors launch everything at once and say so, and
``--max-parallel`` is the knob for walking that down until it fits.
"""

from __future__ import annotations

import os

import pytest

from fugue.helpers.layout import Budget, HardwareBudget, workers_for_concurrency
from fugue.helpers.models import MLP
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.base import Dispatcher
from fugue.training.trainer import JobSpec


class _Strategy(Dispatcher):
    """Concrete stand-in: only the layout helpers are under test."""

    def dispatch(self, jobs, gpu_index, seed, *, workload=None):  # pragma: no cover
        raise NotImplementedError


#: This machine's cores, and no RAM or VRAM to read: the registry's profiles,
#: as patched by each test, are what is planned with.
BUDGET = Budget(HardwareBudget(cpus=os.cpu_count() or 1, ram_mb=None, vram_mb=None))


def _plan(strategy: Dispatcher, jobs: list[JobSpec]) -> tuple[int, int]:
    layout = strategy.plan(jobs, BUDGET)
    return layout.units, layout.workers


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


COMPLETE = {
    "resnet18__cifar10": {"vram_mb": 100.0, "ram_mb": 1000.0, "vram_process_mb": 140.0}
}
HOST = {"ram_worker_mb": 200.0}


@pytest.fixture
def unprofiled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Registries, "_profiles", {}, raising=False)
    monkeypatch.setattr(Registries, "_host_profile", {}, raising=False)


def test_no_profile_runs_everything_at_once(
    unprofiled: None, capsys: pytest.CaptureFixture
) -> None:
    units, workers = _plan(_Strategy(), _jobs(7))
    assert units == 7
    assert workers == workers_for_concurrency(7)
    out = capsys.readouterr().out
    assert "without a memory check" in out
    assert "resnet18__cifar10 (not profiled)" in out


def test_max_parallel_caps_an_unprofiled_run(unprofiled: None) -> None:
    units, _ = _plan(_Strategy(max_parallel=2), _jobs(7))
    assert units == 2


def test_max_parallel_never_exceeds_the_jobs(unprofiled: None) -> None:
    """Ray and MPS divide the card by this figure, and the CSV records it."""
    strategy = _Strategy(max_parallel=8)
    assert _plan(strategy, _jobs(4))[0] == 4
    assert strategy._apply_overrides(2, 1, K=4)[0] == 4


def test_num_workers_is_honoured_without_a_profile(unprofiled: None) -> None:
    _, workers = _plan(_Strategy(num_workers=3), _jobs(7))
    assert workers == 3


def test_overrides_win_over_an_estimate(capsys: pytest.CaptureFixture) -> None:
    units, workers = _Strategy(max_parallel=5, num_workers=1)._apply_overrides(
        2, 8, K=7
    )
    assert (units, workers) == (5, 1)
    out = capsys.readouterr().out
    assert "--max-parallel=5 overrides 2" in out
    assert "--num-workers=1 overrides 8" in out


def test_workers_shrink_as_concurrency_grows() -> None:
    cpus = os.cpu_count() or 1
    assert workers_for_concurrency(1) >= workers_for_concurrency(4 * cpus)
    assert workers_for_concurrency(10**6) == 0
    # Never more than the CPU model allows: jobs·(0.5 + 0.5·W) <= 2·cpus
    for units in (1, 2, 3, 8):
        w = workers_for_concurrency(units)
        assert units * (0.5 + 0.5 * w) <= 2 * cpus + 1e-9


def test_get_model_without_a_profile_still_builds_the_model(monkeypatch) -> None:
    monkeypatch.setattr(Registries, "_profiles", {}, raising=False)
    Registries._unprofiled_warned.clear()

    model = Registries.get_model(
        "mlp", n_classes=1, in_shape=(8,), dataset="cal_housing"
    )

    # The bare module: no wrapper, so parameter names carry no prefix.
    assert isinstance(model, MLP)


def test_unprofiled_warning_is_printed_once(
    monkeypatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(Registries, "_profiles", {}, raising=False)
    Registries._unprofiled_warned.clear()

    for _ in range(3):
        Registries.get_model("mlp", n_classes=1, in_shape=(8,), dataset="cal_housing")

    assert capsys.readouterr().out.count("No RAM/VRAM profile for") == 1


def test_pinned_workers_re_estimate_the_unit_count(monkeypatch) -> None:
    """The estimator answers "how many units fit *given* W workers". Keeping a
    unit count computed for a different W and swapping the workers in is how a
    capped run OOMs anyway."""
    from fugue.helpers import layout

    seen: dict[str, int] = {}

    def fake_estimate(**kwargs):
        seen["num_workers"] = kwargs["num_workers"]
        return 3

    monkeypatch.setattr(layout, "estimate_max_parallel", fake_estimate)
    monkeypatch.setattr(
        layout,
        "optimize_cluster_layout",
        lambda **kw: pytest.fail("must not use the joint optimiser when W is pinned"),
    )

    monkeypatch.setattr(Registries, "_profiles", COMPLETE, raising=False)
    monkeypatch.setattr(Registries, "_host_profile", HOST, raising=False)
    units, workers = _plan(_Strategy(num_workers=6), _jobs(10))
    assert (units, workers) == (3, 6)
    assert seen["num_workers"] == 6
