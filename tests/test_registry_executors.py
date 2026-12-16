"""Tests for the strategy catalog and the workload registry.

The point of both is that a slug is declared once and everything else asks.
These tests pin the two halves of that: the built-ins really resolve (a typo in
an import path would otherwise surface on a GPU box, mid-campaign), and a
newcomer registered at runtime reaches the CLI, the figures and the tables
without any of them being edited.
"""

from __future__ import annotations

import pytest

from fugue.core.workloads import build_workload, register_workload, workload_slugs
from fugue.strategies import catalog as reg


@pytest.fixture
def scratch_registry(monkeypatch):
    """Restore the catalog after a test adds to it."""
    monkeypatch.setattr(reg.STRATEGIES, "_entries", dict(reg.STRATEGIES._entries))


def test_every_built_in_resolves_to_a_class() -> None:
    for strategy in reg.STRATEGIES.values():
        cls = strategy.load()
        assert isinstance(cls, type), strategy.slug


def test_slugs_are_the_ones_already_written_in_the_results() -> None:
    """These strings are values in master_groups.csv, not display names.
    Renaming one orphans every run recorded under the old spelling."""
    assert reg.strategy_slugs() == ["seq", "mp", "ray", "unified_model"]


def test_exactly_one_baseline() -> None:
    baselines = [s.slug for s in reg.STRATEGIES.where(baseline=True)]
    assert baselines == ["seq"]
    assert reg.baseline_slug() == "seq"
    assert reg.parallel_slugs() == ["mp", "ray", "unified_model"]


def test_only_the_baseline_reports_per_job_gpu_metrics() -> None:
    per_group = {s.slug for s in reg.STRATEGIES.where(group_gpu_metrics=True)}
    assert per_group == {"mp", "ray", "unified_model"}


def test_capabilities_are_declared_not_guessed() -> None:
    assert reg.get_strategy("ray").supports_scheduler
    assert not reg.get_strategy("mp").supports_scheduler
    assert reg.get_strategy("unified_model").has_features
    assert not reg.get_strategy("seq").has_features


def test_unknown_slug_lists_what_is_registered() -> None:
    with pytest.raises(ValueError, match="unknown executor 'nope'"):
        reg.get_strategy("nope")


def test_registering_a_new_executor_makes_it_visible(scratch_registry) -> None:
    from fugue.strategies.base import Dispatcher

    class ToyDispatcher(Dispatcher):
        def dispatch(self, jobs, gpu_index, seed, *, workload=None):  # pragma: no cover
            raise NotImplementedError

    @reg.register_strategy
    class Toy(reg.Strategy):
        slug = "toy"
        label = "Toy"
        dispatcher = ToyDispatcher
        trainer = "fugue.strategies.sequential:SequentialTrainer"

    assert reg.get_strategy("toy").parallel
    assert "toy" in reg.strategy_slugs()
    assert reg.get_strategy("toy").label == "Toy"
    assert isinstance(reg.build_dispatcher("toy"), ToyDispatcher)


def test_a_slug_cannot_be_claimed_twice(scratch_registry) -> None:
    class Other(reg.Strategy):
        slug = "seq"
        label = "Other"
        dispatcher = "x:Y"
        trainer = "fugue.strategies.sequential:SequentialTrainer"

    with pytest.raises(ValueError, match="already registered"):
        reg.register_strategy(Other)


def test_a_declaration_must_say_what_it_is(scratch_registry) -> None:
    class Nameless(reg.Strategy):
        label = "Nameless"

    with pytest.raises(TypeError, match="slug"):
        reg.register_strategy(Nameless)


def test_build_passes_only_what_the_executor_declares(scratch_registry) -> None:
    """A scheduler handed to an executor that does not take one is a TypeError
    waiting to happen; the spec is what decides."""
    from fugue.strategies.base import Dispatcher

    seen: dict[str, object] = {}

    class ToyDispatcher(Dispatcher):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(
                max_parallel=kwargs.get("max_parallel"),
                num_workers=kwargs.get("num_workers"),
            )

        def dispatch(self, jobs, gpu_index, seed, *, workload=None):  # pragma: no cover
            raise NotImplementedError

    @reg.register_strategy
    class Toy(reg.Strategy):
        slug = "toy"
        label = "Toy"
        dispatcher = ToyDispatcher
        trainer = "fugue.strategies.sequential:SequentialTrainer"

    from fugue.core.options import RunOptions

    reg.build_dispatcher(
        "toy",
        RunOptions(scheduler="asha", features={"vf": False}, max_parallel=2),
    )
    assert "scheduler" not in seen
    assert "features" not in seen
    assert seen["max_parallel"] == 2


# ── Workloads ────────────────────────────────────────────────────────────────


def test_the_registered_workload_types_are_the_documented_ones() -> None:
    assert set(workload_slugs()) == {"ensemble", "cv", "hpo", "multi_model"}


def test_building_an_unknown_workload_says_what_exists() -> None:
    with pytest.raises(ValueError, match="unknown workload type"):
        build_workload("bogus")


def test_a_plugin_can_add_a_workload_type(monkeypatch) -> None:
    import fugue.core.workloads as workloads

    monkeypatch.setattr(
        workloads.WORKLOADS, "_entries", dict(workloads.WORKLOADS._entries)
    )

    @register_workload("toy")
    class ToyWorkload(workloads.WorkloadStrategy):
        def generate_jobs(self, exp_id, **kwargs):  # pragma: no cover
            return []

    assert "toy" in workload_slugs()
    assert isinstance(build_workload("toy"), ToyWorkload)
