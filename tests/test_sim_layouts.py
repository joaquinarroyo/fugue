"""Tests for registry.sim_layouts — the profile-change impact simulator.

This is the tool you run before committing new RAM/VRAM profiles, to see how
many jobs the estimator would grant afterwards. It was at 0% coverage while
being pure arithmetic, and it is the thing that tells you whether a re-profile
quietly halves the concurrency of an entire campaign.
"""

from __future__ import annotations

import pytest

from registry import sim_layouts as sim

# ── Uniform model ────────────────────────────────────────────────────────────


def test_more_memory_per_job_means_fewer_jobs() -> None:
    light = sim._estimate_uniform(
        vram_mb=100, ram_mb=500, num_workers=0, ray_overhead_mb=0
    )
    heavy = sim._estimate_uniform(
        vram_mb=100, ram_mb=5000, num_workers=0, ray_overhead_mb=0
    )
    assert heavy <= light


def test_more_vram_per_job_means_fewer_jobs() -> None:
    light = sim._estimate_uniform(
        vram_mb=100, ram_mb=500, num_workers=0, ray_overhead_mb=0
    )
    heavy = sim._estimate_uniform(
        vram_mb=10_000, ram_mb=500, num_workers=0, ray_overhead_mb=0
    )
    assert heavy <= light


def test_dataloader_workers_consume_the_budget() -> None:
    """Each worker is a process with its own RAM cost, so asking for more of
    them has to reduce how many jobs fit."""
    none = sim._estimate_uniform(100, 1000, num_workers=0, ray_overhead_mb=0)
    many = sim._estimate_uniform(100, 1000, num_workers=8, ray_overhead_mb=0)
    assert many <= none


def test_at_least_one_job_is_always_granted() -> None:
    """Refusing to schedule anything would strand the run; the estimator is a
    planner, not an admission controller."""
    assert (
        sim._estimate_uniform(10**9, 10**9, num_workers=64, ray_overhead_mb=10**9) >= 1
    )


def test_ray_overhead_reduces_capacity() -> None:
    without = sim._estimate_uniform(100, 1000, 0, ray_overhead_mb=0)
    with_head = sim._estimate_uniform(100, 1000, 0, ray_overhead_mb=8000)
    assert with_head <= without


# ── Two-value (cold/warm) model ──────────────────────────────────────────────


def test_a_cheaper_warm_cost_fits_more_jobs_than_the_uniform_model() -> None:
    """The whole point of measuring a marginal: only the first process pays the
    cold page-cache price."""
    uniform = sim._estimate_uniform(100, 2000, 0, 0)
    two_value = sim._estimate_two_value(
        100, ram_first=2000, ram_marginal=200, num_workers=0, ray_overhead_mb=0
    )
    assert two_value >= uniform


def test_a_marginal_that_is_not_cheaper_falls_back_to_uniform() -> None:
    """Mirrors hardware.py: a marginal at or above the first cost carries no
    information, so the simpler model is used rather than a wrong one."""
    assert sim._estimate_two_value(100, 1000, 1000, 0, 0) == sim._estimate_uniform(
        100, 1000, 0, 0
    )
    assert sim._estimate_two_value(100, 1000, 5000, 0, 0) == sim._estimate_uniform(
        100, 1000, 0, 0
    )


def test_two_value_grants_one_job_when_even_the_first_does_not_fit() -> None:
    assert (
        sim._estimate_two_value(
            100, ram_first=10**9, ram_marginal=1, num_workers=0, ray_overhead_mb=0
        )
        >= 1
    )


# ── Joint optimisation ───────────────────────────────────────────────────────


def test_optimiser_returns_a_job_and_worker_plan() -> None:
    out = sim._optimize_uniform(100, 1000, ray_overhead_mb=0)
    assert set(out) == {"jobs", "workers"}
    assert out["jobs"] >= 1
    assert out["workers"] >= 0


def test_optimiser_never_exceeds_the_job_cap() -> None:
    """Spare headroom must become DataLoader workers, not slots with no job."""
    out = sim._optimize_uniform(1, 1, ray_overhead_mb=0, max_jobs=3)
    assert out["jobs"] <= 3


def test_optimiser_prefers_more_workers_at_equal_job_count() -> None:
    """Given two plans that run the same number of jobs, the one that feeds
    them faster is strictly better."""
    out = sim._optimize_uniform(1, 1, ray_overhead_mb=0, max_jobs=1)
    assert out["jobs"] == 1
    assert out["workers"] >= 1


def test_two_value_optimiser_matches_its_estimator() -> None:
    out = sim._optimize_two_value(100, 2000, 200, ray_overhead_mb=0)
    direct = sim._estimate_two_value(100, 2000, 200, out["workers"], 0)
    assert out["jobs"] == direct


# ── RAM field selection ──────────────────────────────────────────────────────


def test_current_ram_picks_the_plain_field_for_mps() -> None:
    profile = {"ram_mb": 1000, "ram_mb_compiled": 1500, "ram_mb_ray": 800}
    assert sim._get_ram_current(profile, "mp", compiled=False) == 1000


def test_current_ram_prefers_the_compiled_field_when_compiling() -> None:
    """torch.compile holds the Inductor cache in RAM, so the compiled figure
    is the one that bounds concurrency."""
    profile = {"ram_mb": 1000, "ram_mb_compiled": 1500}
    assert sim._get_ram_current(profile, "mp", compiled=True) == 1500


def test_current_ram_prefers_the_ray_specific_field() -> None:
    profile = {"ram_mb": 1000, "ram_mb_ray": 800}
    assert sim._get_ram_current(profile, "ray", compiled=False) == 800


def test_ray_compiled_falls_back_through_the_chain() -> None:
    """Priority: ray+compiled, then compiled, then plain — never skipping to
    the plain figure while a closer measurement exists."""
    assert (
        sim._get_ram_current(
            {"ram_mb": 1000, "ram_mb_compiled": 1500, "ram_mb_ray_compiled": 1900},
            "ray",
            compiled=True,
        )
        == 1900
    )
    assert (
        sim._get_ram_current(
            {"ram_mb": 1000, "ram_mb_compiled": 1500}, "ray", compiled=True
        )
        == 1500
    )
    assert sim._get_ram_current({"ram_mb": 1000}, "ray", compiled=True) == 1000


def test_missing_fields_degrade_to_the_base_measurement() -> None:
    assert sim._get_ram_current({"ram_mb": 700}, "mp", compiled=False) == 700
    assert sim._get_ram_current({"ram_mb": 700}, "ray", compiled=False) == 700


# ── Layout comparison ────────────────────────────────────────────────────────


def test_layouts_are_capped_by_the_job_count() -> None:
    profile = {"vram_mb": 10, "ram_mb": 10, "ram_mb_ray": 10}
    for fn in (sim._layout_current_mps, sim._layout_current_ray):
        out = fn(profile, K=2, compiled=False)
        assert out["jobs"] <= 2


def test_future_layout_uses_the_marginal_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = {
        "vram_mb": 100,
        "ram_mb": 4000,
        "ram_mb_marginal": 200,
        "ram_mb_ray": 4000,
        "ram_mb_ray_marginal": 200,
    }
    future = sim._layout_future_mps(profile, K=64, compiled=False)
    current = sim._layout_current_mps(profile, K=64, compiled=False)
    assert future["jobs"] >= current["jobs"]
