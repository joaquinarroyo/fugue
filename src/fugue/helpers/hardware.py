"""Hardware monitoring utilities for GPU benchmarking."""

from __future__ import annotations

import math
import os
import resource
import threading
import time
from dataclasses import dataclass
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

# Each DataLoader worker (forked process) holds its own copy of transforms + batch buffer
_WORKER_RAM_MB = 200  # ~200 MB per worker process overhead

# Measured once per GPU via subprocess (see get_cuda_context_mb).
# Each independent CUDA context (Ray actors) costs this much VRAM;
# MPS clients share a single context so this only applies to Ray.
_cuda_context_cache: dict[int, float] = {}


def _cuda_context_worker(gpu_index: int, out_q: object) -> None:
    """Subprocess entry: measure VRAM consumed by creating a CUDA context."""
    try:
        import pynvml as _pynvml  # type: ignore

        _pynvml.nvmlInit()
        handle = _pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        before = _pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024**2)
        import torch as _torch

        _torch.zeros(1, device=f"cuda:{gpu_index}")  # triggers context creation
        after = _pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024**2)
        out_q.put(max(0.0, before - after))  # type: ignore[attr-defined]
    except Exception as exc:
        out_q.put(exc)  # type: ignore[attr-defined]


def get_cuda_context_mb(gpu_index: int = 0) -> float:
    """Return VRAM (MB) consumed by creating one CUDA context on *gpu_index*.

    Measured once per GPU in a fresh subprocess (no prior CUDA state) and
    cached for subsequent calls.  Raises RuntimeError if NVML is unavailable
    or the measurement fails.
    """
    if gpu_index in _cuda_context_cache:
        return _cuda_context_cache[gpu_index]

    import multiprocessing as _mp

    ctx = _mp.get_context("spawn")
    q: _mp.Queue = ctx.Queue()
    p = ctx.Process(target=_cuda_context_worker, args=(gpu_index, q))
    p.start()
    result = q.get(timeout=30)
    p.join()

    if isinstance(result, Exception):
        raise RuntimeError(
            f"Failed to measure CUDA context VRAM on GPU {gpu_index}: {result}"
        ) from result
    _cuda_context_cache[gpu_index] = float(result)
    print(f"  [HW] cuda_context_mb={result:.0f} MB (GPU {gpu_index})")
    return _cuda_context_cache[gpu_index]


def get_available_ram_mb() -> float | None:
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


def get_process_rss_mb() -> float:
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
    verbose: bool = True,
    _cached_ram: float | None = None,
    _cached_vram: float | None = None,
    _cached_cpus: int | None = None,
    ram_marginal_mb: float | None = None,
    _cuda_context_mb: float | None = None,
    floor_at_one: bool = True,
    loaders_per_unit: int = 1,
) -> int:
    (
        """
    Estimate the maximum number of parallel training processes the machine can handle without triggering OOM.
    Considers CPU cores, RAM, and VRAM bottlenecks.

    When ram_marginal_mb is provided and less than ram_mb, uses a two-value
    model: first job pays ram_mb (cold page-cache), subsequent jobs pay
    ram_marginal_mb (warm).  N = 1 + floor((usable - first) / marginal).
    Otherwise falls back to the uniform model: N = usable / ram_mb.

    Args:
        vram_mb: Estimated peak GPU VRAM per job (from ModelSpec)
        ram_mb: Estimated RAM per job — first-process cost (cold page-cache)
        ram_marginal_mb: Marginal RAM per additional job (warm page-cache).
            When None or >= ram_mb, falls back to uniform model.
        num_workers: DataLoader workers per job
        gpu_index: CUDA device ordinal
        ram_safety: Fraction of available RAM to consider usable
        vram_safety: Fraction of free VRAM to consider usable
        ray_overhead_mb: Fixed RAM overhead for Ray infrastructure (head, dashboard)
        verbose: Print per-limit breakdown (set False when called in a sweep loop)
        _cached_ram: Pre-read available RAM in MB (skips /proc/meminfo read)
        _cached_vram: Pre-read free VRAM in MB (skips NVML call)
        _cached_cpus: Pre-read CPU count (skips os.cpu_count())
        loaders_per_unit: DataLoaders each unit feeds, each with ``num_workers``
            workers. One for a process per job (MPS, Ray); the unified model's
            single process feeds one per data partition it trains on. Workers
            are charged per loader, the unit's own process and RAM once.
        floor_at_one: Report at least 1, which is what a caller sizing a run
            wants. Pass False to let the answer reach 0, which is the only
            way to learn that not even one job fits — `optimize_cluster_layout`
            needs that to tell a worker count that fits from one that does not.
    Returns:
        Maximum number of parallel jobs (0 only when floor_at_one is False)
    """
        ""
    )
    limits: list[int] = []
    reasons: list[str] = []

    # 1. CPU limit
    #    GPU-bound training: main thread is mostly blocked on CUDA (~0.5 cores).
    #    DataLoader workers on cached datasets are I/O-bound (~0.25 cores each).
    #    2× oversubscription is safe since workers spend most time idle.
    #    No hard ceiling of cpus-1: that was too conservative on machines with
    #    few cores (e.g. 4-core → max 3). RAM/VRAM are the real bottlenecks.
    cpus = _cached_cpus if _cached_cpus is not None else os.cpu_count()
    MAIN_WEIGHT = 0.5  # GPU-bound main loop
    WORKER_WEIGHT = 0.25  # I/O-bound DataLoader workers
    OVERSUB = 2  # moderate oversubscription
    loaders = max(1, loaders_per_unit)
    eff_cores_per_job = MAIN_WEIGHT + 2 * max(num_workers, 0) * WORKER_WEIGHT * loaders
    # A floor of one says "at least one job fits" whatever the budget, which
    # is what a caller sizing a run wants to hear. A caller *choosing* the
    # budget needs the opposite — see `floor_at_one`.
    floor = 1 if floor_at_one else 0
    cpu_limit = max(
        floor,
        math.floor((cpus * OVERSUB) / eff_cores_per_job),
    )
    limits.append(cpu_limit)
    reasons.append(
        f"CPU: {cpus} cores x {OVERSUB}x / {eff_cores_per_job:.1f} eff-cores/job -> {cpu_limit}"
    )

    # 2. RAM limit
    avail_ram = _cached_ram if _cached_ram is not None else get_available_ram_mb()
    if avail_ram is not None:
        usable_ram = (avail_ram - ray_overhead_mb) * ram_safety
        # train+val loaders, per loader the unit feeds
        worker_overhead = num_workers * 2 * _WORKER_RAM_MB * loaders
        overhead_note = (
            f" (- {ray_overhead_mb:.0f}MB overhead)" if ray_overhead_mb > 0 else ""
        )
        # A marginal of 0 is not a cheap second job, it is a broken profile:
        # `_compute_marginal_costs` clamps each delta at 0 and feeds on a
        # running minimum, so one deep transient during the first process can
        # zero every later cost. Admitted, it made `marginal_cost` zero at
        # num_workers=0 — the first count `optimize_cluster_layout` tries — and
        # the division below raised ZeroDivisionError; with workers it gave an
        # absurd concurrency and an OOM instead.
        if ram_marginal_mb is not None and 0 < ram_marginal_mb < ram_mb:
            # Two-value model: first job pays ram_mb (cold), rest pay ram_marginal_mb (warm)
            first_cost = ram_mb + worker_overhead
            marginal_cost = ram_marginal_mb + worker_overhead
            if usable_ram < first_cost:
                ram_limit = floor
            else:
                ram_limit = max(
                    floor, 1 + math.floor((usable_ram - first_cost) / marginal_cost)
                )
            reasons.append(
                f"RAM: {avail_ram:.0f} MB free{overhead_note} × {ram_safety:.0%} | "
                f"first={first_cost:.0f}MB + (N-1)×{marginal_cost:.0f}MB = {ram_limit}"
            )
        else:
            # Uniform model: all jobs pay ram_mb
            ram_per_job = ram_mb + worker_overhead
            ram_limit = max(floor, math.floor(usable_ram / ram_per_job))
            reasons.append(
                f"RAM: {avail_ram:.0f} MB free{overhead_note} × {ram_safety:.0%} / "
                f"{ram_per_job:.0f} MB/job = {ram_limit}"
            )
        limits.append(ram_limit)

    # 3. VRAM limit
    free_vram = (
        _cached_vram if _cached_vram is not None else get_free_vram_mb(gpu_index)
    )
    if free_vram is not None:
        usable_vram = free_vram * vram_safety
        # Ray actors each create an independent CUDA context; MPS shares one.
        if ray_overhead_mb <= 0:
            ctx_overhead: float = 0.0
        elif _cuda_context_mb is not None:
            ctx_overhead = _cuda_context_mb
        else:
            ctx_overhead = get_cuda_context_mb(gpu_index)
        vram_per_job = vram_mb + ctx_overhead
        vram_limit = max(floor, math.floor(usable_vram / vram_per_job))
        limits.append(vram_limit)
        reasons.append(
            f"VRAM: {free_vram:.0f} MB free × {vram_safety:.0%} / "
            f"{vram_per_job:.0f} MB/job = {vram_limit}"
        )

    result = min(limits) if limits else 1
    result = max(floor, result)
    if verbose:
        print(
            f"  [AUTO] estimate_max_parallel(vram={vram_mb}MB, ram={ram_mb}MB, "
            f"workers={num_workers}) -> {result}"
        )
        for r in reasons:
            print(f"         {r}")
    return result


@dataclass(frozen=True)
class HardwareBudget:
    """What a layout gets to spend: cores, host RAM, free VRAM.

    Measured from the running machine by default. It exists as a value so the
    same estimator can answer for hardware you are not sitting in front of —
    which is the whole of what ``fugue simulate`` needs from it.
    """

    cpus: int
    ram_mb: float | None
    vram_mb: float | None
    #: VRAM one independent CUDA context costs (Ray actors pay it, MPS clients
    #: share one). None means "measure it", which needs the GPU: planning for a
    #: machine you are not on has to state it instead.
    cuda_context_mb: float | None = None

    @classmethod
    def measured(cls, gpu_index: int = 0) -> HardwareBudget:
        return cls(
            cpus=os.cpu_count() or 1,
            ram_mb=get_available_ram_mb(),
            vram_mb=get_free_vram_mb(gpu_index),
        )

    def describe(self) -> str:
        ram = f"{self.ram_mb:.0f} MB" if self.ram_mb is not None else "unknown"
        vram = f"{self.vram_mb:.0f} MB" if self.vram_mb is not None else "unknown"
        return f"{self.cpus} cores, {ram} RAM, {vram} free VRAM"


def optimize_cluster_layout(
    vram_mb: float,
    ram_mb: float,
    gpu_index: int,
    ray_overhead_mb: float = 0.0,
    max_jobs: int | None = None,
    ram_marginal_mb: float | None = None,
    hardware: HardwareBudget | None = None,
    verbose: bool = True,
    loaders_per_unit: int = 1,
) -> dict:
    """
    Find the optimal (concurrent_units, num_workers) layout for the current hardware.

    A "concurrent unit" is whatever the caller treats as one parallel
    consumer of VRAM/RAM/CPU: a process for ``MPSExecutor`` / ``RayExecutor``,
    or a sub-model living inside the single process for ``UnifiedModelExecutor``.
    The estimator does not distinguish — it just counts how many such units
    fit under the hardware constraints.

    Iterates over all feasible DataLoader worker counts and selects the
    configuration that maximises concurrent units (GPU saturation), breaking
    ties by maximising num_workers (I/O throughput).

    Args:
        vram_mb: Peak GPU VRAM per concurrent unit (from ModelSpec / profile)
        ram_mb: RAM per concurrent unit (executor-specific — subprocess for MPS, actor for Ray)
        gpu_index: CUDA device ordinal
        ray_overhead_mb: Fixed RAM overhead for Ray infrastructure (pass 0 for MPS)
        max_jobs: Hard cap on concurrent units (e.g. K, the number of actual jobs in the
            group). When set, the search re-optimises worker count for this cap so that
            spare RAM/CPU headroom is allocated to DataLoader workers instead of being
            wasted on phantom extra units.
        loaders_per_unit: DataLoaders each unit feeds; ``"workers"`` is then per
            loader. See :func:`estimate_max_parallel`.
        hardware: Budget to plan against. Defaults to what this machine reports.
            Passing one is how ``fugue simulate`` asks "what layout would these
            profiles give on that box" without having to be on it — and why the
            simulator does not need its own copy of this function.

    Returns:
        Dict with keys ``"jobs"`` (int — concurrent units) and ``"workers"`` (int).
        The ``"jobs"`` key is preserved for backward compatibility with the
        master CSV schema and existing executor call sites.
    """
    # Read the hardware once — it does not change within the sweep loop.
    budget = hardware or HardwareBudget.measured(gpu_index)
    _cached_cpus = budget.cpus
    _cached_ram = budget.ram_mb
    _cached_vram = budget.vram_mb
    _cuda_context_mb = budget.cuda_context_mb

    best: dict = {"jobs": 1, "workers": 0}

    # Workers per loader top out at the CPU count: the most PyTorch itself
    # suggests for one DataLoader (it warns past len(os.sched_getaffinity(0))).
    # It binds per loader and alike for every executor; what all the loaders
    # and processes add up to is the CPU and RAM terms' business.
    for w in range(_cached_cpus + 1):
        hw_jobs = estimate_max_parallel(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            num_workers=w,
            gpu_index=gpu_index,
            ray_overhead_mb=ray_overhead_mb,
            verbose=False,
            _cached_ram=_cached_ram,
            _cached_vram=_cached_vram,
            _cached_cpus=_cached_cpus,
            ram_marginal_mb=ram_marginal_mb,
            _cuda_context_mb=_cuda_context_mb,
            floor_at_one=False,
            loaders_per_unit=loaders_per_unit,
        )
        # A worker count that does not leave room for a single job is not a
        # layout, and the floored estimate could not say so: it reported 1
        # for a budget it had already blown, which then tied with every
        # feasible count and lost only on having fewer workers.
        if hw_jobs < 1:
            continue
        effective = min(max_jobs, hw_jobs) if max_jobs is not None else hw_jobs
        # More workers on a tie, which is right once the ties are only between
        # counts that fit: when the cap is what binds rather than the hardware,
        # the spare capacity is free and belongs in the input pipeline. What
        # made this degenerate was the feasibility test above being absent —
        # `effective` is constant whenever the cap binds at every worker count,
        # so every `w` tied and the largest won regardless of budget, and a
        # caller passing max_jobs=1 (which the unified model does on every run)
        # came back with `workers = os.cpu_count()`, unchecked against RAM.
        if (effective, w) > (best["jobs"], best["workers"]):
            best = {"jobs": effective, "workers": w}

    if verbose:
        print(
            f"  [AUTO] optimize_cluster_layout -> parallel={best['jobs']}, workers={best['workers']}"
        )
    return best


def workers_for_concurrency(concurrent_units: int, loaders_per_unit: int = 1) -> int:
    """DataLoader workers per unit when no RAM/VRAM profile exists.

    Inverts the CPU term of :func:`estimate_max_parallel`. That function asks
    "how many units fit given W workers"; here the unit count is already fixed
    (nothing was measured, so nothing caps it) and the question is the other
    way round: how many workers still fit under the same CPU model.

        jobs <= cpus·2 / (0.5 + 0.5·W)   =>   W <= 4·cpus/jobs - 1

    Capped at the CPU count, the per-DataLoader ceiling every layout uses (the
    most PyTorch suggests for one loader; see ``optimize_cluster_layout``).

    Per loader when a unit feeds several (the unified model's one process
    with a loader per data partition): the same CPU term, divided among them.
    """
    cpus = os.cpu_count() or 1
    per_unit = 4 * cpus / max(1, concurrent_units) - 1
    return max(0, min(cpus, math.floor(per_unit / max(1, loaders_per_unit))))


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
