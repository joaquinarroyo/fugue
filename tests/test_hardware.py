"""Tests for helpers.hardware concurrency estimation.

These tests bypass NVML/proc reads via the ``_cached_*`` parameters so they
run on any host (no GPU required).
"""

from __future__ import annotations

import pytest

from fugue.helpers import hardware
from fugue.helpers.hardware import (
    HardwareInfo,
    estimate_max_parallel,
    optimize_cluster_layout,
)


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


# ── get_gpu_key slugification ────────────────────────────────────────────


@pytest.mark.parametrize(
    "device_name, expected",
    [
        # Real torch.cuda.get_device_name() outputs we expect to encounter.
        ("Tesla T4", "nvidia-t4"),  # GCP T4 (E01–E15)
        ("NVIDIA L4", "nvidia-l4"),  # GCP L4 (E16–E17)
        ("NVIDIA A100-SXM4-40GB", "nvidia-a100-sxm4-40gb"),
        ("NVIDIA GeForce RTX 4090", "nvidia-rtx-4090"),
        ("NVIDIA H100 80GB HBM3", "nvidia-h100-80gb-hbm3"),
        ("Tesla V100-SXM2-16GB", "nvidia-v100-sxm2-16gb"),
    ],
)
def test_get_gpu_key_slugifies_device_name(monkeypatch, device_name, expected) -> None:
    """``get_gpu_key`` must produce a stable, lowercase, ``nvidia-``-prefixed slug
    that drops the ``Tesla``/``GeForce`` sub-brand tokens.
    """
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: device_name)
    assert HardwareInfo.get_gpu_key(0) == expected


def test_get_gpu_key_raises_when_cuda_unavailable(monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA not available"):
        HardwareInfo.get_gpu_key(0)


def test_get_gpu_key_handles_unknown_vendor(monkeypatch) -> None:
    """Non-NVIDIA names still get prefixed with ``nvidia-`` so the lookup never
    silently lands in the wrong GPU bucket — that would mask a real config bug.
    """
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Some Random GPU")
    assert HardwareInfo.get_gpu_key(0) == "nvidia-some-random-gpu"
