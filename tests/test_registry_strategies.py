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


def test_jobs_with_a_process_each_add_up_their_steady_memory() -> None:
    """One process per job (MPS, Ray): the ``units`` largest add up. One process
    for every job (seq, the unified model): the largest."""
    per_job = [30.0, 10.0, 20.0]
    combined = {s.slug: s.group_vram(per_job, 2) for s in reg.STRATEGIES.values()}
    assert combined == {"seq": 30.0, "mp": 50.0, "ray": 50.0, "unified_model": 30.0}
    assert reg.get_strategy("mp").group_vram(per_job, None) == 60.0


def test_capabilities_are_declared_not_guessed() -> None:
    assert reg.get_strategy("ray").takes("scheduler")
    assert not reg.get_strategy("mp").takes("scheduler")
    assert reg.get_strategy("unified_model").features
    assert not reg.get_strategy("seq").features


def test_unknown_slug_lists_what_is_registered() -> None:
    with pytest.raises(ValueError, match="unknown strategy 'nope'"):
        reg.get_strategy("nope")


def test_registering_a_new_executor_makes_it_visible(scratch_registry) -> None:
    """One class is a whole strategy: declared, registered and built."""

    @reg.register_strategy
    class Toy(reg.Strategy):
        slug = "toy"
        label = "Toy"

        def execute(self, units, run):  # pragma: no cover
            return []

    assert reg.get_strategy("toy").parallel
    assert "toy" in reg.strategy_slugs()
    assert reg.get_strategy("toy").label == "Toy"
    assert type(reg.build_strategy("toy")) is Toy


def test_a_slug_cannot_be_claimed_twice(scratch_registry) -> None:
    class Other(reg.Strategy):
        slug = "seq"
        label = "Other"
        implementation = "x:Y"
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
    from fugue.strategies.base import Strategy

    seen: dict[str, object] = {}

    class ToyImpl(Strategy):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(
                max_parallel=kwargs.get("max_parallel"),
                num_workers=kwargs.get("num_workers"),
            )

    @reg.register_strategy
    class Toy(reg.Strategy):
        slug = "toy"
        label = "Toy"
        implementation = ToyImpl
        trainer = "fugue.strategies.sequential:SequentialTrainer"

    from fugue.core.options import RunOptions

    reg.build_strategy(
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


def test_a_declaration_with_an_implementation_names_its_trainer(
    scratch_registry,
) -> None:
    """Left to the default, a variant on another strategy's implementation
    would train with the common trainer instead of that strategy's."""
    with pytest.raises(TypeError, match="trainer"):

        @reg.register_strategy
        class Variant(reg.Strategy):
            slug = "variant"
            label = "Variant"
            implementation = "fugue.strategies.mps:MPSStrategy"


def test_an_implementation_keeps_what_its_declaration_says_about_parallel() -> None:
    class Declared(reg.Strategy):
        parallel = False

    class Runs(Declared):
        pass

    assert Runs.parallel is False
