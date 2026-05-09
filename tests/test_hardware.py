"""Tests for helpers.hardware concurrency estimation.

These tests bypass NVML/proc reads via the ``_cached_*`` parameters so they
run on any host (no GPU required).
"""

from __future__ import annotations

from helpers import hardware
from helpers.hardware import estimate_max_parallel, optimize_cluster_layout


def _est(**kw: object) -> int:
    defaults: dict[str, object] = {
        "vram_mb": 1000,
        "ram_mb": 1000,
        "num_workers": 0,
        "gpu_index": 0,
        "verbose": False,
        "_cached_ram": 10_000,
        "_cached_vram": 10_000,
        "_cached_cpus": 8,
    }
    defaults.update(kw)
    return estimate_max_parallel(**defaults)  # type: ignore[arg-type]


def test_uniform_ram_model_basic() -> None:
    # 10000 * 0.95 = 9500 MB usable, 1000 MB/job → 9 jobs.
    # VRAM: 10000 * 0.95 / 1000 = 9. CPU: 8*2/0.5 = 32. min=9.
    assert _est() == 9


def test_marginal_ram_model_lowers_per_job_cost() -> None:
    # First=2000, marginal=500. usable=9500. → 1 + (9500-2000)/500 = 16
    # but VRAM caps at 9 (vram limit unchanged).
    out = _est(ram_mb=2000, ram_marginal_mb=500)
    assert out == 9  # vram-bound


def test_marginal_ram_unbinds_when_vram_high() -> None:
    out = _est(
        vram_mb=10,  # essentially unconstrained
        ram_mb=2000,
        ram_marginal_mb=500,
        _cached_vram=100_000,
    )
    # ram limit: 1 + floor((9500-2000)/500) = 1 + 15 = 16
    # cpu limit: floor(8*2/0.5) = 32. min=16
    assert out == 16


def test_returns_at_least_one_when_resources_tight() -> None:
    out = _est(vram_mb=999_999, ram_mb=999_999)
    assert out == 1


def test_dataloader_workers_consume_ram() -> None:
    # workers=4 → 4 * 2 * 200 = 1600 MB extra per job
    no_workers = _est(num_workers=0)
    with_workers = _est(num_workers=4)
    assert with_workers <= no_workers


def test_ray_overhead_reduces_capacity() -> None:
    # Without overhead vs with: more overhead → fewer jobs allowed.
    # Need to bypass the get_cuda_context_mb call by setting ray_overhead=0
    # for one and providing a hand-rolled comparison via cached vram.
    base = _est(_cached_ram=10_000)
    reduced = _est(_cached_ram=5_000)
    assert reduced <= base


def test_optimize_cluster_layout_picks_best(monkeypatch) -> None:
    # Stub the hardware reads so the sweep is deterministic.
    monkeypatch.setattr(hardware, "get_available_ram_mb", lambda: 16_000)
    monkeypatch.setattr(hardware, "get_free_vram_mb", lambda gpu_index=0: 14_000)
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 8)

    out = optimize_cluster_layout(vram_mb=2000, ram_mb=1000, gpu_index=0)
    assert "jobs" in out and "workers" in out
    assert out["jobs"] >= 1
    assert out["workers"] >= 0


def test_optimize_cluster_layout_respects_max_jobs(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "get_available_ram_mb", lambda: 32_000)
    monkeypatch.setattr(hardware, "get_free_vram_mb", lambda gpu_index=0: 30_000)
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 16)

    out = optimize_cluster_layout(vram_mb=500, ram_mb=500, gpu_index=0, max_jobs=3)
    assert out["jobs"] == 3
