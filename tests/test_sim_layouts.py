"""Tests for the layout simulator — what a re-profile would do before you commit it.

The tool used to carry its own copy of the estimator, and these tests tested
the copy. That is the failure mode worth guarding now: the simulation has to go
through the same code the executors go through, or it drifts from what it
claims to predict while still printing a confident table.
"""

from __future__ import annotations

import pytest

import fugue.profiling.sim_layouts as sim
from fugue.helpers.hardware import HardwareBudget

# A budget with everything stated, so nothing depends on the machine running
# the suite: CI has no GPU and no MemAvailable to read.
BOX = HardwareBudget(cpus=8, ram_mb=26500, vram_mb=15000, cuda_context_mb=250)

PROFILE = {
    "vram_mb": 229.0,
    "ram_mb": 1318.0,
    "ram_mb_marginal": 1286.0,
    "ram_mb_compiled": 1781.0,
    "ram_mb_ray": 1400.0,
    "ram_mb_ray_marginal": 1300.0,
}


def _registry() -> dict:
    return {
        "X01": {
            "type": "ensemble",
            "model": "ResNet18",
            "dataset": "CIFAR10",
            "committee_size": 5,
        },
        "X02": {
            "type": "hpo",
            "model": "mlp",
            "dataset": "cal_housing",
            "search_space": {"lr": [0.1, 0.01], "batch_size": [32, 64, 128]},
        },
        "X03": {
            "type": "multi_model",
            "models": [
                {"name": "lenet", "dataset": "mnist"},
                {"name": "resnet18", "dataset": "cifar10"},
            ],
        },
    }


# ── Which experiments are simulated, and with what K ─────────────────────────


def test_the_plan_comes_from_the_registry_and_the_workloads() -> None:
    plan = dict((exp, (key, k)) for exp, key, k in sim.experiment_plan(_registry()))
    assert plan["X01"] == ("resnet18__cifar10", 5)  # committee_size, lowercased key
    assert plan["X02"] == ("mlp__cal_housing", 6)  # 2 lrs x 3 batch sizes


def test_an_experiment_with_several_pairs_is_left_out_not_guessed() -> None:
    """A heterogeneous group trains several (model, dataset) pairs at once, so
    no single profile's change explains what happens to it."""
    assert "X03" not in {exp for exp, _, _ in sim.experiment_plan(_registry())}


def test_an_unregistered_workload_type_is_skipped() -> None:
    plan = sim.experiment_plan(
        {"X99": {"type": "quantum", "model": "m", "dataset": "d"}}
    )
    assert plan == []


# ── The layout itself ────────────────────────────────────────────────────────


def test_the_layout_is_capped_by_the_job_count() -> None:
    layout = sim.layout_for(PROFILE, "mp", K=2, compiled=False, hardware=BOX)
    assert layout["jobs"] == 2


def test_ray_fits_fewer_jobs_than_mps_for_the_same_profile() -> None:
    """Ray pays a head process, one CUDA context per actor and per-actor
    overhead; MPS clients share the context. Same numbers, fewer slots."""
    mps = sim.layout_for(PROFILE, "mp", K=64, compiled=False, hardware=BOX)
    ray = sim.layout_for(PROFILE, "ray", K=64, compiled=False, hardware=BOX)
    assert ray["jobs"] < mps["jobs"]


def test_a_smaller_box_grants_fewer_jobs() -> None:
    small = HardwareBudget(cpus=8, ram_mb=4000, vram_mb=15000, cuda_context_mb=250)
    assert (
        sim.layout_for(PROFILE, "mp", K=64, compiled=False, hardware=small)["jobs"]
        < sim.layout_for(PROFILE, "mp", K=64, compiled=False, hardware=BOX)["jobs"]
    )


def test_the_compiled_profile_is_the_one_read_when_compiling() -> None:
    """ram_mb_compiled is larger, so the compiled layout cannot fit more."""
    plain = sim.layout_for(PROFILE, "mp", K=64, compiled=False, hardware=BOX)
    compiled = sim.layout_for(PROFILE, "mp", K=64, compiled=True, hardware=BOX)
    assert compiled["jobs"] <= plain["jobs"]


# ── The comparison ───────────────────────────────────────────────────────────


def test_comparing_against_nothing_reports_only_today() -> None:
    rows = sim.compare(
        {"resnet18__cifar10": PROFILE}, None, hardware=BOX, registry=_registry()
    )
    assert rows and all(row["later"] is None for row in rows)
    # Every parallel executor the registry knows, not a pair named here: the
    # unified model was missing from its own simulator.
    from fugue.core.executors import parallel_slugs

    assert {row["executor"] for row in rows} == set(parallel_slugs())
    assert "unified_model" in {row["executor"] for row in rows}
    assert {row["compile"] for row in rows} == {False, True}


def test_cheaper_profiles_grant_more_jobs() -> None:
    cheap = {**PROFILE, "ram_mb": 300.0, "ram_mb_marginal": 300.0}
    rows = sim.compare(
        {"resnet18__cifar10": PROFILE},
        {"resnet18__cifar10": cheap},
        hardware=BOX,
        registry={
            "X01": {
                "type": "ensemble",
                "model": "resnet18",
                "dataset": "cifar10",
                "committee_size": 32,
            }
        },
    )
    assert rows
    assert any(row["later"]["jobs"] > row["now"]["jobs"] for row in rows)


def test_a_pair_missing_from_the_candidate_is_a_gap_not_a_zero() -> None:
    """A re-profile that skipped a pair must not read as 'unchanged'."""
    rows = sim.compare(
        {"resnet18__cifar10": PROFILE}, {}, hardware=BOX, registry=_registry()
    )
    assert rows and all(row["later"] is None for row in rows)


def test_an_experiment_without_a_profile_is_skipped() -> None:
    assert sim.compare({}, None, hardware=BOX, registry=_registry()) == []


def test_the_table_prints_without_a_gpu(capsys: pytest.CaptureFixture) -> None:
    rows = sim.compare(
        {"resnet18__cifar10": PROFILE}, None, hardware=BOX, registry=_registry()
    )
    sim._print_table(rows, comparing=False)
    out = capsys.readouterr().out
    assert "Exp" in out and "X01" in out


# ── Hardware that is not this machine ────────────────────────────────────────


def test_planning_a_hypothetical_box_does_not_need_a_local_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``fugue simulate --cpus 8 --ram 26500 --vram 15000`` is this module's own
    usage line, and asking an absent GPU what a CUDA context costs raised."""
    import fugue.helpers.hardware as hw

    def no_nvml(gpu_index: int = 0) -> float:
        raise RuntimeError("No module named 'pynvml'")

    monkeypatch.setattr(hw, "get_cuda_context_mb", no_nvml)
    assert sim.cuda_context_mb(0) == sim.FALLBACK_CUDA_CONTEXT_MB
    assert "--cuda-context-mb" in capsys.readouterr().out


def test_a_measured_context_wins_over_the_assumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fugue.helpers.hardware as hw

    monkeypatch.setattr(hw, "get_cuda_context_mb", lambda gpu_index=0: 314.0)
    assert sim.cuda_context_mb(0) == 314.0


def test_a_workload_that_cannot_count_its_jobs_drops_out() -> None:
    """``job_count`` raises NotImplementedError by default, so a plugin
    workload that never overrode it ended the simulation instead of sitting
    it out."""
    from fugue.core.workloads import _WORKLOADS, WorkloadStrategy, register_workload

    @register_workload("uncountable_for_test")
    class _Uncountable(WorkloadStrategy):
        """A workload that never learned to count itself."""

        def generate_jobs(self, exp_id: str, **kwargs):  # pragma: no cover
            return []

    try:
        reg = _registry()
        expected = [exp for exp, _, _ in sim.experiment_plan(reg)]
        reg["X99"] = {
            "type": "uncountable_for_test",
            "model": "mlp",
            "dataset": "mnist",
        }
        assert [exp for exp, _, _ in sim.experiment_plan(reg)] == expected
    finally:
        _WORKLOADS.pop("uncountable_for_test", None)
