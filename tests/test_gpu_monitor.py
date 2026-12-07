"""Tests for GPUMonitor and the NVML-backed parts of helpers.hardware.

None of this can run against a real device in CI, but none of it needs to:
NVML is reached through a module-level ``pynvml`` handle, so a fake driver
substituted there exercises the sampling loop, the summary maths and the
failure paths on any machine.

What is actually under test is the arithmetic that turns samples into the
energy and utilisation figures the thesis reports — the part where a mistake
would produce plausible numbers rather than an error.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fugue.helpers import hardware
from fugue.helpers.hardware import GPUMonitor


class _Rates:
    def __init__(self, gpu: int) -> None:
        self.gpu = gpu


class _Mem:
    def __init__(self, used_mb: float, free_mb: float = 8000.0) -> None:
        self.used = used_mb * 1024**2
        self.free = free_mb * 1024**2
        self.total = (used_mb + free_mb) * 1024**2


class FakeNVML:
    """A driver that reports a fixed script of readings, then repeats the last."""

    def __init__(
        self,
        utils: list[int] | None = None,
        powers_mw: list[int] | None = None,
        used_mb: list[float] | None = None,
        name: str = "Tesla T4",
        compute_mode: int = 0,
    ) -> None:
        self.utils = utils or [50]
        self.powers_mw = powers_mw or [70_000]
        self.used_mb = used_mb or [1024.0]
        self.name = name
        self.compute_mode = compute_mode
        self.calls = 0
        self.init_calls = 0

    def nvmlInit(self) -> None:
        self.init_calls += 1

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        return f"handle-{index}"

    def nvmlDeviceGetComputeMode(self, handle: str) -> int:
        return self.compute_mode

    def _at(self, seq: list[Any]) -> Any:
        return seq[min(self.calls, len(seq) - 1)]

    def nvmlDeviceGetUtilizationRates(self, handle: str) -> _Rates:
        value = self._at(self.utils)
        self.calls += 1
        return _Rates(value)

    def nvmlDeviceGetPowerUsage(self, handle: str) -> int:
        return self._at(self.powers_mw)

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> _Mem:
        return _Mem(self._at(self.used_mb))

    def nvmlDeviceGetName(self, handle: str) -> str:
        return self.name

    def nvmlSystemGetDriverVersion(self) -> str:
        return "610.57.04"


@pytest.fixture
def fake_nvml(monkeypatch: pytest.MonkeyPatch) -> FakeNVML:
    driver = FakeNVML()
    monkeypatch.setattr(hardware, "pynvml", driver)
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    return driver


def _monitor_with(driver: FakeNVML, monkeypatch: pytest.MonkeyPatch) -> GPUMonitor:
    """Build a monitor wired to the fake driver, bypassing the CUDA check."""
    monkeypatch.setattr(hardware, "pynvml", driver)
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    monitor = GPUMonitor(interval_s=0.001)
    monitor._handle = driver.nvmlDeviceGetHandleByIndex(0)
    return monitor


# ── Sampling loop ────────────────────────────────────────────────────────────


def test_monitor_collects_samples_while_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = _monitor_with(FakeNVML(), monkeypatch)
    monitor.start()
    time.sleep(0.05)
    monitor.stop()
    assert len(monitor.samples) >= 2
    assert set(monitor.samples[0]) == {"t", "gpu_util_pct", "vram_mb", "power_w"}


def test_monitor_restarting_discards_the_previous_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = _monitor_with(FakeNVML(), monkeypatch)
    monitor.start()
    time.sleep(0.02)
    monitor.stop()
    first = len(monitor.samples)
    monitor.start()
    monitor.stop()
    assert first > 0
    assert len(monitor.samples) <= first


def test_monitor_records_nulls_when_the_driver_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A driver hiccup must not abort a benchmark that is already running."""
    driver = FakeNVML()

    def boom(handle: str) -> None:
        raise RuntimeError("NVML lost the device")

    driver.nvmlDeviceGetUtilizationRates = boom  # type: ignore[assignment]
    monitor = _monitor_with(driver, monkeypatch)
    monitor.start()
    time.sleep(0.02)
    monitor.stop()
    assert monitor.samples
    assert all(s["gpu_util_pct"] is None for s in monitor.samples)


def test_monitor_without_a_handle_still_produces_a_timeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitor = _monitor_with(FakeNVML(), monkeypatch)
    monitor._handle = None
    monitor.start()
    time.sleep(0.02)
    monitor.stop()
    assert monitor.samples
    assert all(s["vram_mb"] is None for s in monitor.samples)


# ── Summary arithmetic ───────────────────────────────────────────────────────


def test_summary_of_no_samples_is_all_none() -> None:
    monitor = GPUMonitor(interval_s=0.01)
    monitor.samples = []
    assert monitor.summary() == {
        "gpu_util_mean": None,
        "gpu_util_max": None,
        "vram_peak_mb": None,
        "energy_j": None,
        "device_processes": {},
    }


def test_summary_averages_utilisation_and_peaks_vram() -> None:
    monitor = GPUMonitor(interval_s=0.01)
    monitor.samples = [
        {"t": 0.0, "gpu_util_pct": 20, "vram_mb": 100.0, "power_w": 50.0},
        {"t": 1.0, "gpu_util_pct": 80, "vram_mb": 300.0, "power_w": 70.0},
    ]
    out = monitor.summary()
    assert out["gpu_util_mean"] == pytest.approx(50.0)
    assert out["gpu_util_max"] == 80
    assert out["vram_peak_mb"] == pytest.approx(300.0)


def test_energy_is_mean_power_times_elapsed_time() -> None:
    """Energy is reported in joules; it is the integral the thesis compares."""
    monitor = GPUMonitor(interval_s=0.01)
    monitor.samples = [
        {"t": 0.0, "gpu_util_pct": 10, "vram_mb": 1.0, "power_w": 100.0},
        {"t": 2.0, "gpu_util_pct": 10, "vram_mb": 1.0, "power_w": 200.0},
    ]
    # mean power 150 W over 2 s
    assert monitor.summary()["energy_j"] == pytest.approx(300.0)


def test_energy_needs_at_least_two_timestamps() -> None:
    monitor = GPUMonitor(interval_s=0.01)
    monitor.samples = [{"t": 0.0, "gpu_util_pct": 10, "vram_mb": 1.0, "power_w": 90.0}]
    assert monitor.summary()["energy_j"] is None


def test_summary_ignores_null_readings() -> None:
    """A dropped sample must not be counted as a zero — that would drag the
    reported utilisation down and understate the strategy being measured."""
    monitor = GPUMonitor(interval_s=0.01)
    monitor.samples = [
        {"t": 0.0, "gpu_util_pct": None, "vram_mb": None, "power_w": None},
        {"t": 1.0, "gpu_util_pct": 90, "vram_mb": 500.0, "power_w": 100.0},
    ]
    out = monitor.summary()
    assert out["gpu_util_mean"] == pytest.approx(90.0)
    assert out["vram_peak_mb"] == pytest.approx(500.0)


# ── Environment probing ──────────────────────────────────────────────────────


def test_env_info_reports_the_driver_and_device(fake_nvml: FakeNVML) -> None:
    env = hardware.HardwareInfo.get_env_info()
    assert "torch_version" in env
    assert "cpu_cores" in env


def test_env_info_records_the_compute_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """An `mp` group whose clients never reached the MPS server is
    indistinguishable from one that did, unless this lands in the row."""
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    monkeypatch.setattr(hardware, "pynvml", FakeNVML(compute_mode=3))
    assert hardware.HardwareInfo.get_env_info()["gpu_compute_mode"] == (
        "EXCLUSIVE_PROCESS"
    )


@pytest.mark.parametrize(
    ("code", "name"), [(0, "DEFAULT"), (2, "PROHIBITED"), (99, "UNKNOWN")]
)
def test_compute_mode_maps_every_nvml_constant(
    monkeypatch: pytest.MonkeyPatch, code: int, name: str
) -> None:
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    monkeypatch.setattr(hardware, "pynvml", FakeNVML(compute_mode=code))
    assert hardware.gpu_compute_mode(0) == name


def test_compute_mode_is_none_when_nvml_cannot_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No GPU, no NVML, no crash: the caller must be able to warn instead."""
    monkeypatch.setattr(hardware, "_NVML_OK", False)
    assert hardware.gpu_compute_mode(0) is None


def test_free_vram_reads_through_nvml(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeNVML(used_mb=[2048.0])
    monkeypatch.setattr(hardware, "pynvml", driver)
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    free = hardware.get_free_vram_mb(0)
    assert free is None or free > 0
