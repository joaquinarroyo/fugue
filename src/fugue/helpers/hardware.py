"""Hardware monitoring utilities for GPU benchmarking."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import torch

from fugue.helpers.gpu import gpu_key_from_name

_NVML_OK = False
pynvml: object | None = None

try:
    import nvidia_ml_py as pynvml  # type: ignore

    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        _NVML_OK = True
    except Exception:
        _NVML_OK = False


def process_vram_mb(gpu_index: int, pid: int) -> float | None:
    """What NVML attributes to ``pid`` on the device, in MiB, or None.

    Everything the process holds: its CUDA context and loaded modules, the
    libraries' handles and workspaces, and PyTorch's caching allocator. None
    when NVML is missing or does not list the process.
    """
    for proc_pid, _name, mb in _compute_processes(gpu_index):
        if proc_pid == pid:
            return mb
    return None


def _compute_processes(gpu_index: int) -> list[tuple[int, str, float]]:
    """``(pid, name, MiB)`` for every compute process NVML lists on the device."""
    if not _NVML_OK:
        return []
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)  # type: ignore[attr-defined]
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)  # type: ignore[attr-defined]
    except Exception:
        return []
    out = []
    for p in procs:
        used = getattr(p, "usedGpuMemory", None)
        if used is None:
            continue
        try:
            name = pynvml.nvmlSystemGetProcessName(p.pid)  # type: ignore[attr-defined]
        except Exception:
            name = ""
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        out.append((int(p.pid), str(name), used / 2**20))
    return out


# NVML compute modes. Which one the GPU is in decides whether several
# processes can hold a CUDA context at once, so it belongs in the environment
# recorded next to every measurement: an `mp` run whose clients failed to reach
# the MPS server looks identical in the CSV unless this is written down.
_COMPUTE_MODES: dict[int, str] = {
    0: "DEFAULT",
    1: "EXCLUSIVE_THREAD",
    2: "PROHIBITED",
    3: "EXCLUSIVE_PROCESS",
}


def gpu_compute_mode(gpu_index: int = 0) -> str | None:
    """
    Read the compute mode of a GPU.

    Args:
        gpu_index: CUDA device index to query

    Returns:
        The mode name, or None when NVML is unavailable or the query fails
    """
    if not _NVML_OK:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        return _COMPUTE_MODES.get(pynvml.nvmlDeviceGetComputeMode(handle), "UNKNOWN")
    except Exception:
        return None


class HardwareInfo:
    """
    Environment metadata helpers for torch, CUDA, and NVML.
    """

    @staticmethod
    def get_env_info(gpu_index: int = 0) -> dict[str, Any]:
        """
        Get basic environment info for reproducibility.

        Args:
            gpu_index: CUDA device index to query

        Returns:
            Dictionary containing torch version, CUDA version, GPU name, driver version,
            CPU info, and GPU VRAM total
        """
        from fugue.helpers.utils import Utils

        info: dict[str, Any] = {
            "torch_version": getattr(torch, "__version__", None),
            "cuda_version": getattr(torch.version, "cuda", None),
            # Which of the two modes the run used. cudnn benchmark picks its
            # convolution algorithms by timing them, so a run recorded without
            # this column cannot say whether a difference in its output came
            # from the strategy or from how contended the device was.
            "determinism": Utils.determinism_mode(),
        }

        # CPU information
        info["cpu_cores"] = os.cpu_count()
        info["cpu_model"] = HardwareInfo._get_cpu_model()

        # GPU information
        if torch.cuda.is_available():
            try:
                info["gpu_name"] = torch.cuda.get_device_name(gpu_index)
            except Exception:
                info["gpu_name"] = None
        else:
            info["gpu_name"] = None

        if _NVML_OK:
            info["gpu_compute_mode"] = gpu_compute_mode(gpu_index)

            try:
                drv = pynvml.nvmlSystemGetDriverVersion()
                if isinstance(drv, (bytes, bytearray)):
                    drv = drv.decode("utf-8", errors="ignore")
                info["nv_driver_version"] = drv
            except Exception:
                info["nv_driver_version"] = None

            # Get total VRAM
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                info["gpu_vram_total_mb"] = mem.total / (1024**2)
            except Exception:
                info["gpu_vram_total_mb"] = None
        else:
            info["gpu_compute_mode"] = None
            info["nv_driver_version"] = None
            info["gpu_vram_total_mb"] = None

        return info

    @staticmethod
    def get_gpu_key(gpu_index: int = 0) -> str:
        """
        Return a stable slug identifying the GPU, used to namespace
        ``ram_profiles.json`` entries.

        Examples:
            "Tesla T4"                 -> "nvidia-t4"
            "NVIDIA L4"                -> "nvidia-l4"
            "NVIDIA A100-SXM4-40GB"    -> "nvidia-a100-sxm4-40gb"
            "NVIDIA GeForce RTX 4090"  -> "nvidia-rtx-4090"

        The derivation itself lives in :func:`helpers.gpu.gpu_key_from_name`,
        where the figures can reach it without importing torch: they key the
        same buckets off the device name the results recorded.

        Raises ``RuntimeError`` if no CUDA device is available.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — cannot derive GPU key")
        return gpu_key_from_name(torch.cuda.get_device_name(gpu_index))

    @staticmethod
    def _get_cpu_model() -> str | None:
        """
        Get CPU model name from /proc/cpuinfo (Linux only).

        Returns:
            CPU model name or None if unable to read
        """
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return None


# ── Resource-aware concurrency estimation ────────────────────────────────
#
# Nothing below measures what a job costs. Every per-unit and per-group cost
# (tensors, the VRAM a process holds outside PyTorch's allocator, the RAM of a
# DataLoader worker, Ray's head and actors) is read from the measured profile
# by the executor and passed in. What is read here at run time is the machine's
# budget: free VRAM, available RAM, the CPU count.


def get_free_vram_mb(gpu_index: int = 0) -> float | None:
    """
    Get free GPU VRAM via NVML.

    Args:
        gpu_index: CUDA device index to query

    Returns:
        Free VRAM in megabytes or None if NVML unavailable
    """
    if not _NVML_OK:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem.free / (1024**2)
    except Exception:
        return None


class GPUMonitor:
    """
    Samples GPU utilization, power, and memory using NVML. Captures time series data and computes summary statistics.

    Fields:
        interval_s: Sampling interval in seconds
        gpu_index: CUDA device index to monitor
    """

    def __init__(self, interval_s: float = 0.2, gpu_index: int = 0):
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        # Every process that comes onto the device during the group, with its
        # peak: the group's jobs, and any process it needs that no job owns,
        # such as MPS's server. Those already there when the monitor is built
        # belong to someone else: build it when the group begins, before the
        # executor sets anything up.
        self._before: set[int] = {
            pid for pid, _name, _mb in _compute_processes(gpu_index)
        }
        self._proc_peak: dict[int, float] = {}
        self._proc_last: set[int] = set()
        self._stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._handle = None
        self._t0: float = 0.0

        if _NVML_OK and torch.cuda.is_available():
            try:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self._handle = None

    def start(self) -> None:
        """
        Start background sampling thread.
        """
        self._stop.clear()
        self.samples = []
        self._proc_peak = {}
        self._proc_last = set()
        self._t0 = time.time()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self) -> None:
        """
        Stop sampling thread.
        """
        self._stop.set()
        if hasattr(self, "_thr"):
            self._thr.join(timeout=2)

    def _run(self) -> None:
        """
        Background sampling loop.
        """
        while not self._stop.is_set():
            ts = time.time() - self._t0

            util = None
            pwr_w = None
            mem_mb = None

            if self._handle is not None:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                    pwr_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                    mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    mem_mb = mem.used / (1024**2)
                except Exception:
                    pass
            seen = set()
            for pid, _name, mb in _compute_processes(self.gpu_index):
                if pid in self._before:
                    continue
                seen.add(pid)
                self._proc_peak[pid] = max(self._proc_peak.get(pid, 0.0), mb)
            self._proc_last = seen

            self.samples.append(
                {
                    "t": ts,
                    "gpu_util_pct": util,
                    "vram_mb": mem_mb,
                    "power_w": pwr_w,
                }
            )
            time.sleep(self.interval_s)

    def summary(self) -> dict[str, Any]:
        """
        Compute summary statistics from samples.

        Returns:
            Dictionary containing gpu_util_mean, gpu_util_max, vram_peak_mb, and energy_j
        """
        # Only the processes still on the device at the end: one that left
        # early (a compile helper, a crashed worker) was not part of the
        # steady state.
        shared = {
            "device_processes": {
                pid: mb for pid, mb in self._proc_peak.items() if pid in self._proc_last
            }
        }
        if not self.samples:
            return {
                "gpu_util_mean": None,
                "gpu_util_max": None,
                "vram_peak_mb": None,
                "energy_j": None,
                **shared,
            }

        # Extract non-null values
        utils = [
            s["gpu_util_pct"] for s in self.samples if s["gpu_util_pct"] is not None
        ]
        vrams = [s["vram_mb"] for s in self.samples if s["vram_mb"] is not None]
        powers = [s["power_w"] for s in self.samples if s["power_w"] is not None]
        times = [s["t"] for s in self.samples]

        # GPU utilization stats
        gpu_util_mean = sum(utils) / len(utils) if utils else None
        gpu_util_max = max(utils) if utils else None

        # VRAM peak
        vram_peak_mb = max(vrams) if vrams else None

        # Energy approximation: mean_power * total_time
        energy_j = None
        if powers and len(times) >= 2:
            total_time = max(times) - min(times)
            mean_power = sum(powers) / len(powers)
            energy_j = mean_power * total_time

        return {
            "gpu_util_mean": gpu_util_mean,
            "gpu_util_max": gpu_util_max,
            "vram_peak_mb": vram_peak_mb,
            "energy_j": energy_j,
            **shared,
        }
