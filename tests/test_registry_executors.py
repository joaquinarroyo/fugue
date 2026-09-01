"""Tests for the executor and workload registries.

The point of both is that a slug is declared once and everything else asks.
These tests pin the two halves of that: the built-ins really resolve (a typo in
an import path would otherwise surface on a GPU box, mid-campaign), and a
newcomer registered at runtime reaches the CLI, the figures and the tables
without any of them being edited.
"""

from __future__ import annotations

import pytest

from fugue.core.executors import registry as reg
from fugue.core.workloads import build_workload, register_workload, workload_slugs


@pytest.fixture
def scratch_registry():
    """Restore the registry after a test adds to it."""
    saved = dict(reg._REGISTRY)
    yield
    reg._REGISTRY.clear()
    reg._REGISTRY.update(saved)


def test_every_built_in_resolves_to_a_class() -> None:
    for spec in reg.executor_specs():
        cls = spec.load()
        assert isinstance(cls, type), spec.slug


def test_slugs_are_the_ones_already_written_in_the_results() -> None:
    """These strings are values in master_groups.csv, not display names.
    Renaming one orphans every run recorded under the old spelling."""
    assert reg.executor_slugs() == ["seq", "mp", "ray", "unified_model"]


def test_exactly_one_baseline() -> None:
    baselines = [s.slug for s in reg.executor_specs() if s.baseline]
    assert baselines == ["seq"]
    assert reg.baseline_slug() == "seq"
    assert reg.parallel_slugs() == ["mp", "ray", "unified_model"]


def test_only_the_baseline_reports_per_job_gpu_metrics() -> None:
    assert reg.group_metric_slugs() == {"mp", "ray", "unified_model"}


def test_capabilities_are_declared_not_guessed() -> None:
    assert reg.get_executor("ray").supports_scheduler
    assert not reg.get_executor("mp").supports_scheduler
    assert reg.get_executor("unified_model").has_features
    assert not reg.get_executor("seq").has_features


def test_unknown_slug_lists_what_is_registered() -> None:
    with pytest.raises(ValueError, match="unknown executor 'nope'"):
        reg.get_executor("nope")


def test_registering_a_new_executor_makes_it_visible(scratch_registry) -> None:
    from fugue.core.executors.base import ExecutionStrategy

    @reg.register_executor("toy", label="Toy", color="#123456")
    class ToyExecutor(ExecutionStrategy):
        def execute(self, jobs, gpu_index, seed):  # pragma: no cover
            raise NotImplementedError

    assert "toy" in reg.executor_slugs()
    assert reg.executor_labels()["toy"] == "Toy"
    assert reg.executor_colors()["toy"] == "#123456"
    assert isinstance(reg.build_executor("toy"), ToyExecutor)


def test_a_slug_cannot_be_claimed_twice(scratch_registry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        reg.register_spec(reg.ExecutorSpec(slug="seq", label="Other"))


def test_build_passes_only_what_the_executor_declares(scratch_registry) -> None:
    """A scheduler handed to an executor that does not take one is a TypeError
    waiting to happen; the spec is what decides."""
    from fugue.core.executors.base import ExecutionStrategy

    seen: dict[str, object] = {}

    @reg.register_executor("toy", label="Toy")
    class ToyExecutor(ExecutionStrategy):
        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(
                max_parallel=kwargs.get("max_parallel"),
                num_workers=kwargs.get("num_workers"),
            )

        def execute(self, jobs, gpu_index, seed):  # pragma: no cover
            raise NotImplementedError

    reg.build_executor("toy", scheduler="asha", features=object(), max_parallel=2)
    assert "scheduler" not in seen
    assert "features" not in seen
    assert seen["max_parallel"] == 2


# ── Schedulers ───────────────────────────────────────────────────────────────


def test_the_pruning_schedulers_are_the_ones_the_executor_declares() -> None:
    """The quality figures used to spell this as ``executor != "ray" or
    scheduler == "fifo"``: two literals in a module the executor cannot
    correct. FIFO trains every trial to the end, so it is not in the set."""
    pruning = reg.pruning_schedulers()
    assert pruning == {"asha", "median", "hyperband"}
    assert "fifo" not in pruning
    assert pruning <= set(reg.scheduler_choices())


def test_an_executor_without_schedulers_declares_no_pruning(
    scratch_registry,
) -> None:
    reg.register_spec(reg.ExecutorSpec(slug="plain", label="Plain", cls=object))
    assert "plain" not in reg.scheduled_slugs()
    assert reg.pruning_schedulers() == {"asha", "median", "hyperband"}


# ── Workloads ────────────────────────────────────────────────────────────────


def test_the_registered_workload_types_are_the_documented_ones() -> None:
    assert set(workload_slugs()) == {"ensemble", "cv", "hpo", "multi_model"}


def test_building_an_unknown_workload_says_what_exists() -> None:
    with pytest.raises(ValueError, match="unknown workload type"):
        build_workload("bogus")


def test_a_plugin_can_add_a_workload_type() -> None:
    import fugue.core.workloads as workloads

    saved = dict(workloads._WORKLOADS)
    try:

        @register_workload("toy")
        class ToyWorkload(workloads.WorkloadStrategy):
            def generate_jobs(self, exp_id, **kwargs):  # pragma: no cover
                return []

        assert "toy" in workload_slugs()
        assert isinstance(build_workload("toy"), ToyWorkload)
    finally:
        workloads._WORKLOADS.clear()
        workloads._WORKLOADS.update(saved)
