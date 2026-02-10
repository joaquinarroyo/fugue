"""Hardware monitoring utilities for GPU benchmarking."""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, List, Optional

import torch

_NVML_OK = False
pynvml: Optional[object] = None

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


class HardwareInfo:
    """Environment metadata helpers (torch, CUDA, NVML)."""

    @staticmethod
    def get_env_info(gpu_index: int = 0) -> Dict[str, Any]:
        """Get basic environment info for reproducibility."""
        info: Dict[str, Any] = {
            "torch_version": getattr(torch, "__version__", None),
            "cuda_version": getattr(torch.version, "cuda", None),
        }

        if torch.cuda.is_available():
            try:
                info["gpu_name"] = torch.cuda.get_device_name(gpu_index)
            except Exception:
                info["gpu_name"] = None
        else:
            info["gpu_name"] = None

        if _NVML_OK:
            try:
                drv = pynvml.nvmlSystemGetDriverVersion()
                if isinstance(drv, (bytes, bytearray)):
                    drv = drv.decode("utf-8", errors="ignore")
                info["nv_driver_version"] = drv
            except Exception:
                info["nv_driver_version"] = None
        else:
            info["nv_driver_version"] = None

        return info


# ── Resource-aware concurrency estimation ────────────────────────────────

# Each DataLoader worker (forked process) holds its own copy of transforms + batch buffer
_WORKER_RAM_MB = 100  # ~100 MB per worker process overhead


def _get_available_ram_mb() -> Optional[float]:
    """Read available RAM from /proc/meminfo (Linux only)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0  # kB → MB
    except Exception:
        pass
    return None


def _get_free_vram_mb(gpu_index: int = 0) -> Optional[float]:
    """Get free GPU VRAM via NVML."""
    if not _NVML_OK:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem.free / (1024**2)
    except Exception:
        return None


def estimate_max_parallel(
    vram_mb: float,
    ram_mb: float,
    num_workers: int = 2,
    gpu_index: int = 0,
    ram_safety: float = 0.80,
    vram_safety: float = 0.85,
) -> int:
    """
    Estimate the maximum number of parallel training processes the machine
    can handle without triggering OOM.

    Considers three bottlenecks and returns the minimum:
        1. CPU cores / threads-per-job  (each job = 1 main + 2×num_workers)
        2. Available RAM  / RAM-per-job
        3. Free GPU VRAM  / VRAM-per-job

    Args:
        vram_mb:      Estimated peak GPU VRAM per job (from ModelSpec)
        ram_mb:       Estimated base process RAM per job (from ModelSpec)
        num_workers:  DataLoader workers per job
        gpu_index:    CUDA device ordinal
        ram_safety:   Fraction of available RAM to consider usable (default 80%)
        vram_safety:  Fraction of free VRAM to consider usable (default 85%)

    Returns:
        max_parallel ≥ 1
    """
    limits: List[int] = []
    reasons: List[str] = []

    # 1. CPU limit
    #    Main training thread is GPU-bound (CPU usage ≈ 0.5 core).
    #    DataLoader workers are I/O-bound (disk reads + transforms), spending
    #    most time blocked on queues/IO → weight each at 0.25 cores.
    #    We allow 2× oversubscription since even the weighted cores overcount
    #    actual CPU demand (workers are mostly idle, main waits on GPU).
    #    Reserve 1 core for system/OS overhead.
    cpus = os.cpu_count() or 2
    MAIN_WEIGHT = 0.5  # GPU-bound main loop
    WORKER_WEIGHT = 0.25  # I/O-bound DataLoader workers
    OVERSUB = 2  # workers are mostly idle
    eff_cores_per_job = MAIN_WEIGHT + 2 * max(num_workers, 0) * WORKER_WEIGHT
    cpu_limit = max(
        1,
        min(
            cpus - 1,  # reserve 1 for OS
            math.floor(
                (cpus * OVERSUB) / eff_cores_per_job
            ),  # weighted oversubscription
        ),
    )
    limits.append(cpu_limit)
    reasons.append(
        f"CPU: {cpus} cores × {OVERSUB}x / {eff_cores_per_job:.1f} eff-cores/job → {cpu_limit}"
    )

    # 2. RAM limit — base process + DataLoader worker overhead
    avail_ram = _get_available_ram_mb()
    if avail_ram is not None:
        usable_ram = avail_ram * ram_safety
        worker_overhead = num_workers * 2 * _WORKER_RAM_MB  # train+val loaders
        ram_per_job = ram_mb + worker_overhead
        ram_limit = max(1, math.floor(usable_ram / ram_per_job))
        limits.append(ram_limit)
        reasons.append(
            f"RAM: {avail_ram:.0f} MB free × {ram_safety:.0%} / "
            f"{ram_per_job:.0f} MB/job = {ram_limit}"
        )

    # 3. VRAM limit
    free_vram = _get_free_vram_mb(gpu_index)
    if free_vram is not None:
        usable_vram = free_vram * vram_safety
        vram_per_job = vram_mb
        vram_limit = max(1, math.floor(usable_vram / vram_per_job))
        limits.append(vram_limit)
        reasons.append(
            f"VRAM: {free_vram:.0f} MB free × {vram_safety:.0%} / "
            f"{vram_per_job:.0f} MB/job = {vram_limit}"
        )

    result = min(limits) if limits else 1
    result = max(1, result)

    print(
        f"  [AUTO] estimate_max_parallel(vram={vram_mb}MB, ram={ram_mb}MB, "
        f"workers={num_workers}) → {result}"
    )
    for r in reasons:
        print(f"         {r}")

    return result


class GPUMonitor:
    """
    Samples GPU utilization, power, and memory using NVML.

    Captures (t, gpu_util_pct, vram_mb, power_w) and computes only essential summary stats.
    """

    def __init__(self, interval_s: float = 0.2, gpu_index: int = 0):
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self._stop = threading.Event()
        self.samples: List[Dict[str, Any]] = []
        self._handle = None
        self._t0: float = 0.0

        if _NVML_OK and torch.cuda.is_available():
            try:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            except Exception:
                self._handle = None

    def start(self) -> None:
        """Start background sampling thread."""
        self._stop.clear()
        self.samples = []
        self._t0 = time.time()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self) -> None:
        """Stop sampling thread."""
        self._stop.set()
        if hasattr(self, "_thr"):
            self._thr.join(timeout=2)

    def _run(self) -> None:
        """Background sampling loop."""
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

            self.samples.append(
                {
                    "t": ts,
                    "gpu_util_pct": util,
                    "vram_mb": mem_mb,
                    "power_w": pwr_w,
                }
            )
            time.sleep(self.interval_s)

    def summary(self) -> Dict[str, Any]:
        """
        Compute summary statistics from samples.

        Returns metrics for benchmark:
        - gpu_util_mean, gpu_util_max
        - vram_peak_mb
        - energy_j (approximated as mean_power * total_time)
        """
        if not self.samples:
            return {
                "gpu_util_mean": None,
                "gpu_util_max": None,
                "vram_peak_mb": None,
                "energy_j": None,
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
        }
