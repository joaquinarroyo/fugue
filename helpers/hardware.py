"""Hardware monitoring utilities for GPU benchmarking."""

from __future__ import annotations

import math
import os
import resource
import threading
import time
from typing import Any

import torch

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
        info: dict[str, Any] = {
            "torch_version": getattr(torch, "__version__", None),
            "cuda_version": getattr(torch.version, "cuda", None),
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
            info["nv_driver_version"] = None
            info["gpu_vram_total_mb"] = None

        return info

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

# Each DataLoader worker (forked process) holds its own copy of transforms + batch buffer
_WORKER_RAM_MB = 200  # ~200 MB per worker process overhead


def _get_available_ram_mb() -> float | None:
    """
    Read available RAM from /proc/meminfo (Linux only).

    Returns:
        Available RAM in megabytes or None if unable to read
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0  # kB → MB
    except Exception:
        pass
    return None


def _get_free_vram_mb(gpu_index: int = 0) -> float | None:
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


def _get_process_rss_mb() -> float:
    """Current RSS of this process in MB (used to estimate spawn overhead)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (FileNotFoundError, ValueError):
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def estimate_max_parallel(
    vram_mb: float,
    ram_mb: float,
    num_workers: int,
    gpu_index: int,
    ram_safety: float = 0.95,
    vram_safety: float = 0.95,
    ray_overhead_mb: float = 0.0,
) -> int:
    """
    Estimate the maximum number of parallel training processes the machine can handle without triggering OOM.
    Considers CPU cores, RAM, and VRAM bottlenecks.
    Args:
        vram_mb: Estimated peak GPU VRAM per job (from ModelSpec)
        ram_mb: Estimated base process RAM per job (from ModelSpec)
        num_workers: DataLoader workers per job
        gpu_index: CUDA device ordinal
        ram_safety: Fraction of available RAM to consider usable
        vram_safety: Fraction of free VRAM to consider usable
        ray_overhead_mb: Fixed RAM overhead for Ray infrastructure (head, dashboard)
    Returns:
        Maximum number of parallel jobs (minimum value is 1)
    """
    limits: list[int] = []
    reasons: list[str] = []

    # 1. CPU limit
    #    GPU-bound training: main thread is mostly blocked on CUDA (~0.5 cores).
    #    DataLoader workers on cached datasets are I/O-bound (~0.25 cores each).
    #    2× oversubscription is safe since workers spend most time idle.
    #    No hard ceiling of cpus-1: that was too conservative on machines with
    #    few cores (e.g. 4-core → max 3). RAM/VRAM are the real bottlenecks.
    cpus = os.cpu_count()
    MAIN_WEIGHT = 0.5  # GPU-bound main loop
    WORKER_WEIGHT = 0.25  # I/O-bound DataLoader workers
    OVERSUB = 2  # moderate oversubscription
    eff_cores_per_job = MAIN_WEIGHT + 2 * max(num_workers, 0) * WORKER_WEIGHT
    cpu_limit = max(
        1,
        math.floor((cpus * OVERSUB) / eff_cores_per_job),
    )
    limits.append(cpu_limit)
    reasons.append(
        f"CPU: {cpus} cores x {OVERSUB}x / {eff_cores_per_job:.1f} eff-cores/job -> {cpu_limit}"
    )

    # 2. RAM limit — base process + DataLoader worker overhead + Ray overhead
    avail_ram = _get_available_ram_mb()
    if avail_ram is not None:
        usable_ram = (avail_ram - ray_overhead_mb) * ram_safety
        worker_overhead = num_workers * 2 * _WORKER_RAM_MB  # train+val loaders
        ram_per_job = ram_mb + worker_overhead
        ram_limit = max(1, math.floor(usable_ram / ram_per_job))
        limits.append(ram_limit)
        overhead_note = (
            f" - {ray_overhead_mb:.0f}MB overhead" if ray_overhead_mb > 0 else ""
        )
        reasons.append(
            f"RAM: {avail_ram:.0f} MB free{overhead_note} × {ram_safety:.0%} / "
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
        f"workers={num_workers}) -> {result}"
    )
    for r in reasons:
        print(f"         {r}")
    return result


def optimize_cluster_layout(
    vram_mb: float,
    ram_mb: float,
    gpu_index: int,
    ray_overhead_mb: float = 0.0,
    max_jobs: int | None = None,
) -> dict:
    """
    Find the optimal (jobs, num_workers) layout for the current hardware.

    Iterates over all feasible DataLoader worker counts and selects the
    configuration that maximises parallel jobs (GPU saturation), breaking
    ties by maximising num_workers (I/O throughput).

    Args:
        vram_mb: Peak GPU VRAM per job (from ModelSpec / profile)
        ram_mb: Base process RAM per job (including spawn baseline)
        gpu_index: CUDA device ordinal
        ray_overhead_mb: Fixed RAM overhead for Ray infrastructure (pass 0 for MPS)
        max_jobs: Hard cap on parallel jobs (e.g. K, the number of actual jobs in the
            group). When set, the search re-optimises worker count for this cap so that
            spare RAM/CPU headroom is allocated to DataLoader workers instead of being
            wasted on phantom extra jobs.

    Returns:
        Dict with keys ``"jobs"`` (int) and ``"workers"`` (int).
    """
    best: dict = {"jobs": 1, "workers": 0}
    max_possible_workers = os.cpu_count() or 1

    for w in range(max_possible_workers + 1):
        hw_jobs = estimate_max_parallel(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            num_workers=w,
            gpu_index=gpu_index,
            ray_overhead_mb=ray_overhead_mb,
        )
        effective = min(max_jobs, hw_jobs) if max_jobs is not None else hw_jobs
        if effective > best["jobs"] or (
            effective == best["jobs"] and w > best["workers"]
        ):
            best = {"jobs": effective, "workers": w}

    print(
        f"  [AUTO] optimize_cluster_layout -> jobs={best['jobs']}, workers={best['workers']}"
    )
    return best


def compute_theoretical_limits(
    vram_per_job_mb: float,
    ram_per_job_mb: float,
    num_workers: int,
    gpu_index: int = 0,
    vram_safety: float = 0.95,
) -> dict[str, Any]:
    """
    Compute the analytical upper bound on concurrent jobs from measurable resources.

    Uses only VRAM and CPU/RAM ceilings — the two resources reliably measurable
    without kernel-level profiling. GPU SM occupancy is intentionally excluded:
    NVML gpu_util is a time-based busy/idle metric, not SM occupancy, so
    floor(100 / gpu_util) would always predict N≈1 and is not meaningful.
    The empirical saturation point (where throughput plateaus) reveals SM limits
    implicitly via the sweep curve.

    Args:
        vram_per_job_mb: Peak VRAM consumed by a single job (MB)
        ram_per_job_mb: Peak RAM consumed by a single job (MB)
        num_workers: DataLoader workers per job
        gpu_index: CUDA device index
        vram_safety: Fraction of free VRAM to consider usable (default 0.95)

    Returns:
        Dict with keys:
            N_max_vram (int): jobs fitting in free VRAM
            N_max_cpu (int): jobs fitting in CPU/RAM
            N_theoretical (int): min(N_max_vram, N_max_cpu)
            binding_resource (str): "vram" | "cpu"
            details (dict): free_vram_mb for diagnostics
    """
    free_vram_mb = _get_free_vram_mb(gpu_index)

    # VRAM ceiling
    N_max_vram = max(1, math.floor(free_vram_mb * vram_safety / vram_per_job_mb))

    # CPU/RAM ceiling
    N_max_cpu = estimate_max_parallel(
        vram_mb=vram_per_job_mb,
        ram_mb=ram_per_job_mb,
        num_workers=num_workers,
        gpu_index=gpu_index,
    )

    ceilings = {"vram": N_max_vram, "cpu": N_max_cpu}
    N_theoretical = min(ceilings.values())
    binding_resource = min(ceilings, key=lambda k: ceilings[k])

    return {
        "N_max_vram": N_max_vram,
        "N_max_cpu": N_max_cpu,
        "N_theoretical": N_theoretical,
        "binding_resource": binding_resource,
        "details": {"free_vram_mb": free_vram_mb},
    }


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
            mem_bw_util = None
            pwr_w = None
            mem_mb = None

            if self._handle is not None:
                try:
                    rates = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                    util = rates.gpu
                    mem_bw_util = rates.memory
                    pwr_w = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                    mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    mem_mb = mem.used / (1024**2)
                except Exception:
                    pass

            self.samples.append(
                {
                    "t": ts,
                    "gpu_util_pct": util,
                    "mem_bw_util_pct": mem_bw_util,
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
        if not self.samples:
            return {
                "gpu_util_mean": None,
                "gpu_util_max": None,
                "mem_bw_util_mean": None,
                "mem_bw_util_max": None,
                "vram_peak_mb": None,
                "energy_j": None,
            }

        # Extract non-null values
        utils = [
            s["gpu_util_pct"] for s in self.samples if s["gpu_util_pct"] is not None
        ]
        mem_bws = [
            s["mem_bw_util_pct"]
            for s in self.samples
            if s.get("mem_bw_util_pct") is not None
        ]
        vrams = [s["vram_mb"] for s in self.samples if s["vram_mb"] is not None]
        powers = [s["power_w"] for s in self.samples if s["power_w"] is not None]
        times = [s["t"] for s in self.samples]

        # GPU utilization stats
        gpu_util_mean = sum(utils) / len(utils) if utils else None
        gpu_util_max = max(utils) if utils else None

        # Memory bandwidth utilization stats
        mem_bw_util_mean = sum(mem_bws) / len(mem_bws) if mem_bws else None
        mem_bw_util_max = max(mem_bws) if mem_bws else None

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
            "mem_bw_util_mean": mem_bw_util_mean,
            "mem_bw_util_max": mem_bw_util_max,
            "vram_peak_mb": vram_peak_mb,
            "energy_j": energy_j,
        }
