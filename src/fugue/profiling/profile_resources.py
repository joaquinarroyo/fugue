"""
profile_resources.py — Empirical RAM/VRAM profiling per (model, dataset).

Profiles are executor-specific: MPS jobs run in plain subprocesses, Ray jobs
run inside real Ray actors, and the unified model has a placeholder for future work.
MemAvailable deltas from the parent capture the true system-level cost (RSS +
mmap, page cache, triton .so caches, etc.).

Besides the tensors (``vram_mb``) each pair records what a training process
holds on the device outside PyTorch's allocator — its CUDA context, loaded
modules, library handles — as a process of its own (``vram_process_mb``,
``vram_process_compiled_mb``) and as an MPS client (``vram_process_mps_mb``,
``vram_process_mps_compiled_mb``, measured under an MPS daemon this profiler
starts). The machine-level costs go in the bucket's ``_host`` section: RAM per
DataLoader worker (``ram_worker_mb``), Ray's head node (``ram_ray_head_mb``)
and the MPS server's VRAM (``vram_mps_server_mb``). Each Ray actor's own
runtime is inside ``ram_mb_ray*``, not apart. The concurrency estimator reads
all of them from here and measures none of them at run time.

The file and its directory are created if missing, and written after each
phase, so a phase that fails keeps what the earlier ones measured.

Usage:
    fugue profile [--gpu 0] [--output PATH] [--margin 1.1] [--no-mps]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import multiprocessing as mp
import queue
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="torch._dynamo")
import os
import resource
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logging.getLogger("torch._inductor").setLevel(logging.ERROR)

from fugue.core.executors import MPSExecutor, RayExecutor
from fugue.core.workloads import workload_class
from fugue.helpers import paths
from fugue.helpers.compiling import COMPILE_MODES, DEFAULT_COMPILE_MODE
from fugue.helpers.hardware import (
    HardwareInfo,
    _compute_processes,
    gpu_compute_mode,
    process_vram_mb,
)
from fugue.helpers.registries import HOST_KEY, Registries

#: How NVML names the MPS server process (its path ends in this).
_MPS_SERVER = "nvidia-cuda-mps-server"

# ============================================================
# Config extraction
# ============================================================


def build_profile_configs() -> list[dict[str, Any]]:
    """
    Extract unique model-dataset combinations from experiment registry.

    Multi-model experiments (``type == "multi_model"``) expose a list of
    per-job dicts under ``cfg["models"]`` instead of scalar
    ``model`` / ``dataset`` / ``batch_size`` keys; each entry is treated as
    its own config so the profiler iterates over (lenet/MNIST,
    ResNet18/CIFAR-10, ...).  Existing (model, dataset) pairs reuse their
    larger batch size, so re-profiling is unnecessary when E16 reuses
    profiles already populated by E01–E15.

    Returns:
        List of configuration dictionaries with model, dataset, batch_size, lr, and amp
    """
    seen: set[tuple[str, str]] = set()
    configs: list[dict[str, Any]] = []

    def _add_or_merge(
        model: str,
        dataset: str,
        batch_size: int,
        lr: float,
        amp: bool,
        task: str,
    ) -> None:
        key = (model, dataset)
        if key in seen:
            for c in configs:
                if c["model"] == model and c["dataset"] == dataset:
                    c["batch_size"] = max(c["batch_size"], batch_size)
            return
        seen.add(key)
        configs.append(
            {
                "model": model,
                "dataset": dataset,
                "batch_size": batch_size,
                "lr": lr,
                "amp": amp,
                "task": task,
            }
        )

    # Which models an experiment trains is the workload's business, asked of it
    # exactly as `fugue validate` does. Special-casing the `multi_model` slug
    # and reading `exp["model"]` for everything else meant a registered
    # workload of the same shape — several models, no single top-level one —
    # killed the whole command with a bare KeyError before measuring anything.
    for exp_id, exp in sorted(Registries.RUNS.items()):
        try:
            workload = workload_class(exp.get("type"))
        except ValueError as exc:
            print(f"  [WARN] {exp_id}: {exc} — skipping")
            continue

        # A search space widens the batch size: the profile has to cover the
        # largest one the sweep can pick, not the nominal one.
        default_bs = exp.get("batch_size", 64)
        if exp.get("type") == "hpo" and "search_space" in exp:
            default_bs = max(exp["search_space"].get("batch_size", [default_bs]))

        for model, dataset in workload.model_dataset_pairs(exp):
            if not model or not dataset:
                continue
            entry = _entry_for(exp, model, dataset)
            _add_or_merge(
                model=model,
                dataset=dataset,
                batch_size=entry.get("batch_size", default_bs),
                lr=entry.get("lr", exp.get("lr", 0.001)),
                amp=entry.get("amp", exp.get("amp", False)),
                task=entry.get("task", exp.get("task", "classification")),
            )

    return configs


def _entry_for(exp: dict[str, Any], model: str, dataset: str) -> dict[str, Any]:
    """The per-model block of a multi-model definition, or an empty one.

    A workload that lists its models gives each its own batch size and task;
    one with a single top-level model has none, and every field falls back to
    the experiment. Matched on the pair rather than by index because
    ``model_dataset_pairs`` promises the pairs, not their order in the file.
    """
    for entry in exp.get("models") or []:
        if entry.get("name") == model and entry.get("dataset") == dataset:
            return entry
    return {}


# ============================================================
# RAM measurement
# ============================================================


def _proc_field(field: str) -> float:
    """
    Read a field from /proc/self/status and return value in MB.

    Args:
        field: Field name to read (e.g., "VmRSS:", "VmHWM:")

    Returns:
        Field value in megabytes
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field):
                    return int(line.split()[1]) / 1024.0
    except (FileNotFoundError, ValueError):
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_mb() -> float:
    """
    Get current RSS (Resident Set Size) in MB.

    Returns:
        Current RSS in megabytes
    """
    return _proc_field("VmRSS:")


def hwm_mb() -> float:
    """
    Get peak RSS (High Water Mark) in MB.

    Returns:
        Peak RSS in megabytes
    """
    return _proc_field("VmHWM:")


def non_allocator_vram_mb(gpu: int) -> float | None:
    """VRAM this process holds on ``gpu`` outside PyTorch's caching allocator.

    What NVML attributes to the process minus what the allocator has reserved,
    read at the same moment: the CUDA context, loaded modules, cuBLAS/cuDNN
    handles and workspaces. Under MPS the process is a client and the figure
    is the client's share, the server's context being outside it. None when
    NVML cannot attribute memory to the process.
    """
    torch.cuda.synchronize(gpu)
    held = process_vram_mb(gpu, os.getpid())
    if held is None:
        return None
    return max(0.0, held - torch.cuda.memory_reserved(gpu) / 2**20)


def mps_server_vram_mb(gpu: int) -> float | None:
    """VRAM NVML attributes to the MPS server on ``gpu``, or None if none is listed.

    The server starts with its first client, so a client asking while it
    trains sees it — which is also the proof that it is a client.
    """
    servers = [mb for _pid, name, mb in _compute_processes(gpu) if _MPS_SERVER in name]
    return max(servers) if servers else None


# ============================================================
# Profile one config
# ============================================================


def profile_one(
    cfg: dict[str, Any],
    gpu: int,
    compile_: bool = False,
    hold_queue: mp.Queue | None = None,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Profile RAM and VRAM usage for one model-dataset configuration.

    Args:
        cfg: Configuration dictionary with model, dataset, batch_size, lr, amp
        gpu: CUDA device index
        compile_: Whether to apply torch.compile before training
        compile_mode: The torch.compile mode, the one the executors will use
        hold_queue: If provided, the process pauses at peak memory (before
            cleanup) by sending ("ready", None) and waiting for "done".
            Used by profile_subprocess_n so the parent can sample MemAvailable
            while the process is still at its training peak.

    Returns:
        Dictionary with ram_net_mb, vram_peak_mb, epoch_s, and samples
    """
    gc.collect()
    # Measure RAM before CUDA init so the profile includes the host-side
    # CUDA context cost (~150-250 MB) that each parallel worker pays.
    ram_before = rss_mb()

    torch.cuda.set_device(gpu)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(gpu)

    device = torch.device(f"cuda:{gpu}")

    train_ds, _, n_classes, in_shape = Registries.get_dataset(cfg["dataset"])
    model: nn.Module = Registries.build_module(cfg["model"], n_classes, in_shape).to(
        device
    )

    if compile_:
        model = cast(nn.Module, torch.compile(model, mode=compile_mode))

    loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    task = cfg.get("task", "classification")
    criterion = nn.MSELoss() if task == "regression" else nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])

    model.train()
    samples = 0
    t0 = time.perf_counter()

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        with torch.amp.autocast(device_type="cuda", enabled=cfg["amp"]):
            out = model(data)
            if task == "regression":
                out = out.squeeze(-1)
                loss = criterion(out, target)
            elif task == "language_modeling":
                # logits (B, S, V), target (B, S) → flatten for CE
                b, s, v = out.shape
                loss = criterion(out.reshape(b * s, v), target.reshape(b * s))
            else:
                loss = criterion(out, target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        samples += data.size(0)

    elapsed = time.perf_counter() - t0
    # Compiled runs: use peak RSS (VmHWM) to capture torch.compile spike.
    # Baseline runs: use current RSS — no transient spike to worry about.
    ram_net = (hwm_mb() if compile_ else rss_mb()) - ram_before
    vram_peak = torch.cuda.max_memory_allocated(gpu) / (1024**2)
    # Read while the model and optimizer are still alive, as in a training run.
    vram_process = non_allocator_vram_mb(gpu)
    mps_server = mps_server_vram_mb(gpu)

    # Pause at peak (model + optimizer still allocated) so the parent can
    # sample MemAvailable before we free anything.
    if hold_queue is not None:
        hold_queue.put(("ready", None))
        hold_queue.get()  # wait for "done" from parent

    del model, optimizer, criterion, scaler, loader, train_ds
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ram_net_mb": round(ram_net, 1),
        "vram_peak_mb": round(vram_peak, 1),
        "vram_process_mb": None if vram_process is None else round(vram_process, 1),
        "mps_server_mb": None if mps_server is None else round(mps_server, 1),
        "epoch_s": round(elapsed, 1),
        "samples": samples,
    }


# ============================================================
# Subprocess isolation
# ============================================================


def _subprocess_worker(
    cfg: dict[str, Any],
    gpu: int,
    compile_: bool,
    queue: mp.Queue,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> None:
    """Entry point for isolated profiling subprocess.

    Protocol (via queue):
      proc  → parent : ("ready", None)   — training done, at peak, before cleanup
      parent→ proc   : "done"            — parent sampled MemAvailable, ok to cleanup
      proc  → parent : ("result", dict)  — cleanup done, result available
    """
    try:
        result = profile_one(
            cfg, gpu, compile_=compile_, hold_queue=queue, compile_mode=compile_mode
        )
        queue.put(("result", result))
    except Exception as exc:
        queue.put(("error", exc))


def _get_mem_available_mb() -> float | None:
    """Read MemAvailable from /proc/meminfo (Linux only)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def _drop_page_cache() -> bool:
    """Drop Linux page/dentry/inode cache (requires root or CAP_SYS_ADMIN).

    Must be called before taking the baseline MemAvailable for the first
    process so that proc1 measures a true cold-start cost (libs loaded from
    disk).  Do NOT call between proc1 and proc2 — the warm marginal should
    reflect the real page-cache sharing that happens in production.

    Returns True if the drop succeeded, False if permissions were denied.
    """
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        time.sleep(0.3)
        return True
    except PermissionError:
        pass
    # Fallback: passwordless sudo (common on GCP/cloud VMs)
    try:
        result = subprocess.run(
            ["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
            capture_output=True,
            timeout=5,
        )
        if result.returncode == 0:
            time.sleep(0.3)
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return False


class _MemSampler:
    """Background thread that samples MemAvailable at a fixed interval.

    Tracks the minimum MemAvailable observed, which corresponds to the
    peak memory consumption of whatever is running concurrently.
    """

    def __init__(self, interval_s: float = 0.2):
        import threading

        self._interval = interval_s
        self._stop = threading.Event()
        self._min: float | None = None
        self._baseline: float | None = _get_mem_available_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> _MemSampler:
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            val = _get_mem_available_mb()
            if val is not None and (self._min is None or val < self._min):
                self._min = val
            self._stop.wait(self._interval)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @property
    def min_observed(self) -> float | None:
        """Return the minimum MemAvailable seen since the sampler started."""
        return self._min

    @property
    def peak_consumption_mb(self) -> float | None:
        """Return baseline - min_observed (= peak RAM consumed)."""
        if self._baseline is not None and self._min is not None:
            return max(0.0, self._baseline - self._min)
        return None


def profile_subprocess(
    cfg: dict[str, Any],
    gpu: int,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Profile in a single spawned subprocess — matches MPS worker behaviour.

    Uses continuous MemAvailable sampling from the parent while the child trains.
    The minimum MemAvailable observed corresponds to peak consumption.

    Returns:
        Profile result dict with ram_net_mb, vram_peak_mb, epoch_s.
    """
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()

    sampler = _MemSampler(interval_s=0.2).start()

    proc = ctx.Process(
        target=_subprocess_worker, args=(cfg, gpu, compile_, queue, compile_mode)
    )
    proc.start()

    msg_type, _ = queue.get()  # ("ready", None) — child at peak, before cleanup
    if msg_type == "error":
        sampler.stop()
        proc.join()
        raise _

    # Child is at peak (model+optimizer still allocated) — capture final sample
    sampler.stop()
    queue.put("done")  # release child to proceed with cleanup

    msg_type, payload = queue.get()  # ("result", dict) — after cleanup
    proc.join()
    if msg_type == "error":
        raise payload
    result = payload

    peak = sampler.peak_consumption_mb
    if peak is not None:
        result["ram_net_mb"] = round(peak, 1)
        result["ram_method"] = "memavailable_sampled"
    else:
        result["ram_method"] = "rss"

    return result


def profile_ray_actor(
    cfg: dict[str, Any],
    gpu: int,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Profile inside a real Ray actor — captures actor overhead, object store,
    CUDA context, and triton cache costs that plain subprocesses don't have.

    Uses continuous MemAvailable sampling.  The sampler starts *after* Ray init
    so the measured delta reflects only the actor cost (the estimator accounts
    for Ray head overhead separately).

    Returns:
        Profile result dict with ram_net_mb, vram_peak_mb, epoch_s.
    """
    import ray

    mem_before_ray = _get_mem_available_mb()

    was_init = ray.is_initialized()
    if not was_init:
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=78 * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=False,
            include_dashboard=False,
        )

    mem_after_init = _get_mem_available_mb()

    # Start sampling *after* ray.init — we only want the per-actor cost
    sampler = _MemSampler(interval_s=0.2).start()

    @ray.remote(num_gpus=1.0, num_cpus=0.5)
    class _ProfileActor:
        def run(self, cfg: dict, gpu: int, compile_: bool, mode: str) -> dict:
            return profile_one(cfg, gpu, compile_=compile_, compile_mode=mode)

    actor = _ProfileActor.remote()  # type: ignore[attr-defined]
    result = ray.get(actor.run.remote(cfg, gpu, compile_, compile_mode))

    sampler.stop()

    ray.kill(actor)
    del actor

    if not was_init:
        ray.shutdown()

    peak = sampler.peak_consumption_mb
    if peak is not None:
        result["ram_net_mb"] = round(peak, 1)
        result["ram_method"] = "memavailable_ray_sampled"
    else:
        result["ram_method"] = "rss"

    if mem_before_ray is not None and mem_after_init is not None:
        result["ram_ray_init_mb"] = round(max(0.0, mem_before_ray - mem_after_init), 1)

    return result


def _compute_marginal_costs(
    baseline: float, mem_samples: list[float]
) -> tuple[list[float], float]:
    """Compute incremental MemAvailable drops and average marginal cost.

    Returns (costs, ram_marginal) where costs[0] is the cold first-process
    cost and costs[1:] are warm subsequent deltas.
    """
    prev = baseline
    costs: list[float] = []
    for mem in mem_samples:
        costs.append(max(0.0, prev - mem))
        prev = mem
    ram_marginal = sum(costs[1:]) / len(costs[1:]) if len(costs) > 1 else costs[0]
    return costs, ram_marginal


def profile_subprocess_n(
    cfg: dict[str, Any],
    gpu: int,
    n: int = 3,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Launch n subprocesses sequentially, each staying alive, to measure how
    RAM cost changes from cold to warm page-cache.

    Each subprocess trains, sends its result, then waits. Once proc i signals
    ready, MemAvailable is sampled while all procs 0..i are alive. This gives:
      cost_1 = baseline - mem_1  (cold libs)
      cost_2 = mem_1 - mem_2     (warm libs, only private mem)
      cost_3 = mem_2 - mem_3     (idem)

    Returns:
        Dict with ram_first_mb (cold), ram_marginal_mb (avg of subsequent
        deltas), vram_peak_mb, epoch_s, and costs_mb list.
    """
    ctx = mp.get_context("spawn")
    queues: list[mp.Queue] = [ctx.Queue() for _ in range(n)]
    procs: list[Any] = []  # ctx.Process returns SpawnProcess (Process subclass)
    mem_samples: list[float] = []
    first_result: dict[str, Any] | None = None

    dropped = _drop_page_cache()
    if not dropped:
        print(
            "    [warn] drop_caches failed (no root?) — first cost may be underestimated"
        )
    baseline = _get_mem_available_mb()
    if baseline is None:
        raise RuntimeError("Cannot read /proc/meminfo")

    # _MemSampler runs throughout all n processes so that transient spikes
    # (e.g. torch.compile daemon subprocesses) are captured even if they
    # terminate before the hold_queue pause.  We record the sampler's running
    # minimum after each proc reaches its hold point; the deepest drop seen
    # so far is the peak including any compile spike.
    sampler = _MemSampler(interval_s=0.1).start()

    # Launch procs one by one.  Each proc pauses at peak (hold_queue) and
    # waits for "done" before cleaning up.  We do NOT send "done" until all n
    # procs have reached their peak so that procs 0..i-1 remain alive while
    # proc i trains:
    #   cost[0] = deepest MemAvailable drop during proc0's training (incl. compile)
    #   cost[1] = additional drop while proc1 trains with proc0 alive
    #   cost[2] = idem with proc0+proc1 alive
    for i in range(n):
        proc = ctx.Process(
            target=_subprocess_worker,
            args=(cfg, gpu, compile_, queues[i], compile_mode),
        )
        proc.start()
        procs.append(proc)

        # Poll with timeout so we detect subprocess crashes that happen before
        # the try/except in _subprocess_worker (e.g. CUDA init failures).
        msg_type, payload = None, None
        while True:
            try:
                msg_type, payload = queues[i].get(timeout=5.0)
                break
            except queue.Empty:
                if not proc.is_alive():
                    sampler.stop()
                    for j in range(i):
                        queues[j].put("done")
                    for p in procs:
                        p.join()
                    raise RuntimeError(
                        f"Subprocess {i} died before sending a message "
                        f"(exit code {proc.exitcode}). "
                        "Check CUDA driver/library compatibility on this GPU."
                    ) from None
        _ = payload
        if msg_type == "error":
            sampler.stop()
            for j in range(i):
                queues[j].put("done")
            for p in procs:
                p.join()
            raise _ if isinstance(_, BaseException) else RuntimeError(str(_))

        time.sleep(0.5)  # let compile daemons settle / memory stabilise
        # Use sampler minimum — captures the true peak including compile spike,
        # even if daemons already terminated by the hold_queue pause.
        mem_samples.append(sampler.min_observed or _get_mem_available_mb() or baseline)
        # Keep proc i alive so the next proc trains against procs 0..i footprint.

    sampler.stop()

    # All n procs are now paused at their peak.  Release them all to clean up.
    for q in queues:
        q.put("done")

    # Collect results (each proc sends ("result", dict) after cleanup)
    results: list[dict[str, Any]] = []
    for i in range(n):
        msg_type, payload = queues[i].get()
        if msg_type == "error":
            raise payload
        results.append(payload)
    for p in procs:
        p.join()

    costs, ram_marginal = _compute_marginal_costs(baseline, mem_samples)
    first_result = results[0]
    # The largest of the n processes: each holds a context of its own.
    held = [
        r["vram_process_mb"] for r in results if r.get("vram_process_mb") is not None
    ]
    return {
        "costs_mb": [round(c, 1) for c in costs],
        "ram_first_mb": round(costs[0], 1),
        "ram_marginal_mb": round(ram_marginal, 1),
        "vram_peak_mb": first_result["vram_peak_mb"],
        "vram_process_mb": max(held) if held else None,
        "epoch_s": first_result["epoch_s"],
    }


def profile_ray_actor_n(
    cfg: dict[str, Any],
    gpu: int,
    n: int = 3,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Launch n Ray actors sequentially, each staying alive, to measure
    incremental RAM costs inside the Ray runtime.

    Because the Ray head already loaded torch/cuda before actor 1 starts,
    all actors typically pay the marginal cost (no cold-cache spike). This
    function verifies that empirically via the same delta approach as
    profile_subprocess_n.

    Returns:
        Dict with ram_first_mb, ram_marginal_mb, vram_peak_mb, epoch_s,
        costs_mb list, and ram_ray_init_mb.
    """
    import ray

    mem_before_ray = _get_mem_available_mb()

    was_init = ray.is_initialized()
    if not was_init:
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=78 * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=False,
            include_dashboard=False,
        )

    mem_after_init = _get_mem_available_mb()

    # Drop page cache after ray.init so actor1 measures a true cold-start cost.
    # ray.init overhead is captured separately via mem_before_ray / mem_after_init.
    dropped = _drop_page_cache()
    if not dropped:
        print(
            "    [warn] drop_caches failed (no root?) — first actor cost may be underestimated"
        )
    baseline = _get_mem_available_mb()
    if baseline is None:
        raise RuntimeError("Cannot read /proc/meminfo after ray.init")

    gpu_frac = 1.0 / n

    @ray.remote(num_gpus=gpu_frac, num_cpus=0.5)
    class _ProfileActorN:
        def run(self, cfg: dict, gpu: int, compile_: bool, mode: str) -> dict:
            return profile_one(cfg, gpu, compile_=compile_, compile_mode=mode)

    actors = []
    mem_samples: list[float] = []
    first_result: dict[str, Any] | None = None

    for _ in range(n):
        actor = _ProfileActorN.remote()  # type: ignore[attr-defined]
        actors.append(actor)
        result = ray.get(actor.run.remote(cfg, gpu, compile_, compile_mode))
        if first_result is None:
            first_result = result
        time.sleep(0.5)
        mem_samples.append(_get_mem_available_mb() or baseline)

    for actor in actors:
        ray.kill(actor)

    if not was_init:
        ray.shutdown()

    costs, ram_marginal = _compute_marginal_costs(baseline, mem_samples)
    assert first_result is not None
    out: dict[str, Any] = {
        "costs_mb": [round(c, 1) for c in costs],
        "ram_first_mb": round(costs[0], 1),
        "ram_marginal_mb": round(ram_marginal, 1),
        "vram_peak_mb": first_result["vram_peak_mb"],
        "epoch_s": first_result["epoch_s"],
    }

    if mem_before_ray is not None and mem_after_init is not None:
        out["ram_ray_init_mb"] = round(max(0.0, mem_before_ray - mem_after_init), 1)

    return out


def profile_ray_concurrent(
    cfg: dict[str, Any],
    gpu: int,
    n: int = 3,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Profile RAM by launching n Ray actors CONCURRENTLY and measuring peak.

    All n actors train simultaneously (including compilation for compile_=True).
    A continuous _MemSampler captures the minimum MemAvailable during the full
    concurrent training window — this is the true peak including:
      - n compiled models' .so files mapped in parallel
      - n sets of triton daemons coexisting during compilation
      - concurrent activation/gradient memory during backward passes

    Per-actor cost = (baseline − min_MemAvailable) / n

    This replaces the sequential profile_ray_actor_n for compiled jobs where
    simultaneous execution produces higher memory pressure than sequential
    profiling can capture.

    Returns:
        Dict with ram_per_actor_mb, vram_peak_mb, epoch_s, n_actors.
    """
    import ray

    RayExecutor.setup_env()
    was_init = ray.is_initialized()
    if not was_init:
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=78 * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=False,
            include_dashboard=False,
        )

    # Baseline after ray.init — this is the production starting state.
    # (drop_caches is not useful here: Ray head keeps PyTorch in RSS.)
    baseline = _get_mem_available_mb()
    if baseline is None:
        raise RuntimeError("Cannot read /proc/meminfo")

    gpu_frac = 1.0 / n

    @ray.remote(num_gpus=gpu_frac, num_cpus=0.5)
    class _ConcurrentActor:
        def run(self, cfg: dict, gpu: int, compile_: bool, mode: str) -> dict:
            return profile_one(cfg, gpu, compile_=compile_, compile_mode=mode)

    actors = [_ConcurrentActor.remote() for _ in range(n)]  # type: ignore[attr-defined]

    # Launch all actors simultaneously; sampler runs during concurrent training.
    sampler = _MemSampler(interval_s=0.1).start()
    refs = [actor.run.remote(cfg, gpu, compile_, compile_mode) for actor in actors]
    results = ray.get(refs)  # blocks until all n actors finish
    sampler.stop()

    for actor in actors:
        ray.kill(actor)
    if not was_init:
        ray.shutdown()

    min_mem = sampler.min_observed
    if min_mem is None:
        min_mem = _get_mem_available_mb() or baseline
    total_drop = max(0.0, baseline - min_mem)
    ram_per_actor = total_drop / n

    first_result = results[0]
    return {
        "ram_per_actor_mb": round(ram_per_actor, 1),
        "total_drop_mb": round(total_drop, 1),
        "vram_peak_mb": first_result["vram_peak_mb"],
        "epoch_s": first_result["epoch_s"],
        "n_actors": n,
    }


def profile_mps_clients(
    configs: list[dict[str, Any]], gpu: int, compile_mode: str = DEFAULT_COMPILE_MODE
) -> tuple[dict[str, dict[str, float | None]], float | None] | None:
    """Non-allocator VRAM of one process as an MPS client, eager and compiled.

    Returns ``({model__dataset: {"eager": MB, "compiled": MB}}, server_MB)``,
    or None, with a warning, when MPS cannot be set up here (no root, no
    ``nvidia-cuda-mps-control``, a PROHIBITED GPU): a missing measurement
    leaves the mp executor unestimated, which is better than losing the rest.

    The profiler starts the MPS daemon itself, under EXCLUSIVE_PROCESS like
    the executor does, so whether the process was a client is known rather
    than guessed. A measurement counts only when that is confirmed: the GPU
    was in EXCLUSIVE_PROCESS (a non-client could not have started), or the
    client saw the MPS server in NVML. Otherwise the process may have had a
    context of its own, and the value is dropped with a warning.
    ``server_MB`` is the largest VRAM NVML attributed to the server while a
    client trained, or None if it was never listed.
    """
    from fugue.core.executors.mps import MPSManager, exclusive_process

    out: dict[str, dict[str, float | None]] = {}
    servers: list[float] = []
    try:
        with exclusive_process(gpu):
            exclusive = gpu_compute_mode(gpu) == "EXCLUSIVE_PROCESS"
            if not MPSManager.start(gpu_index=gpu):
                print("  [warn] MPS did not start: skipping the MPS-client pass")
                return None
            try:
                for cfg in configs:
                    key = f"{cfg['model']}__{cfg['dataset']}"
                    fields: dict[str, float | None] = {}
                    for label, compiled in (("eager", False), ("compiled", True)):
                        r = profile_subprocess(
                            cfg, gpu, compile_=compiled, compile_mode=compile_mode
                        )
                        server = r.get("mps_server_mb")
                        if server is not None:
                            servers.append(server)
                        if exclusive or server is not None:
                            fields[label] = r.get("vram_process_mb")
                        else:
                            print(
                                f"  [warn] {key} ({label}): not confirmed as an MPS "
                                "client (GPU not in EXCLUSIVE_PROCESS, no MPS server "
                                "in NVML); not recorded"
                            )
                            fields[label] = None
                    out[key] = fields
            finally:
                MPSManager.stop()
    except Exception as exc:  # setting the mode, the daemon, a client failing
        print(f"  [warn] MPS-client pass failed ({exc}): skipping it")
        return None
    return out, (max(servers) if servers else None)


def _worker_ram_child(cfg: dict[str, Any], n_workers: int, out_q: mp.Queue) -> None:
    """Spawned: RAM that ``n_workers`` DataLoader workers add, per worker.

    The loader is built the way training builds it (fork, persistent workers)
    in a process that never touches the GPU. MemAvailable is sampled while the
    workers feed up to 200 batches, and the deepest drop below the moment
    before they started is divided among them.
    """
    try:
        train_ds, _, _, _ = Registries.get_dataset(cfg["dataset"])
        loader = DataLoader(
            train_ds,
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=n_workers,
            persistent_workers=True,
            multiprocessing_context="fork",
        )
        gc.collect()
        time.sleep(0.5)
        sampler = _MemSampler(interval_s=0.1).start()
        it = iter(loader)
        for _ in range(min(len(loader), 200)):
            next(it)
        time.sleep(0.5)
        sampler.stop()
        peak = sampler.peak_consumption_mb
        del it, loader
        out_q.put(("ok", None if peak is None else peak / n_workers))
    except Exception as exc:
        out_q.put(("error", repr(exc)))


def profile_worker_ram(cfg: dict[str, Any], n_workers: int = 2) -> float | None:
    """RAM per DataLoader worker process for this pair's dataset, or None."""
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker_ram_child, args=(cfg, n_workers, q))
    proc.start()
    try:
        kind, payload = q.get(timeout=600)
    finally:
        proc.join(timeout=30)
    if kind == "error":
        raise RuntimeError(f"worker RAM measurement failed: {payload}")
    return payload


def profile_ray_head() -> float:
    """RAM of Ray's head node: the MemAvailable drop across ``ray.init``.

    With the executor's arguments, and nothing else started. What each actor
    costs is not measured here: ``ram_mb_ray`` already holds it, runtime
    included, because its baseline is taken after ``ray.init`` and before the
    actor exists. Needs a Ray that is not running yet.
    """
    import ray

    if ray.is_initialized():
        raise RuntimeError("Ray is already running: its head cannot be measured")
    RayExecutor.setup_env()
    gc.collect()
    time.sleep(0.3)
    before = _get_mem_available_mb()
    ray.init(
        num_cpus=os.cpu_count() or 4,
        num_gpus=1,
        object_store_memory=78 * 1024 * 1024,
        ignore_reinit_error=True,
        logging_level="error",
        configure_logging=False,
        log_to_driver=False,
        include_dashboard=False,
    )
    try:
        time.sleep(1.0)
        after = _get_mem_available_mb()
    finally:
        ray.shutdown()
    if before is None or after is None:
        raise RuntimeError("Cannot read /proc/meminfo")
    return max(0.0, before - after)


def profile_unified_model(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """Placeholder for unified-model executor profiling (not yet implemented)."""
    raise NotImplementedError("Unified-model profiler not yet implemented")


# ============================================================
# Main
# ============================================================


def select_configs(args) -> list[dict]:
    """Which (model, dataset) pairs this invocation will measure.

    Either the pair named on the command line, or every pair the experiment
    catalogue mentions, optionally narrowed by ``--filter``.
    """
    if bool(args.model) != bool(args.dataset):
        raise SystemExit("fugue profile: --model and --dataset go together")

    if args.model:
        configs = [
            {
                "model": args.model,
                "dataset": args.dataset,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "amp": args.amp,
                "task": args.task,
            }
        ]
    else:
        configs = build_profile_configs()

    if args.filter:
        configs = [c for c in configs if f"{c['model']}__{c['dataset']}" == args.filter]
        if not configs:
            raise SystemExit(
                f"No experiment uses {args.filter!r}. To measure a pair that is "
                f"in no experiment, name it: `fugue profile --model M --dataset D`."
            )
    return configs


def build_parser() -> argparse.ArgumentParser:
    """What `fugue profile` accepts."""
    parser = argparse.ArgumentParser()
    # Must land where Registries reads from. A CWD-relative default meant that
    # running the installed `fugue profile` from a work directory wrote a
    # profile nobody would ever load, and the next run still reported the
    # profile as missing — pointing at the command that had just succeeded.
    parser.add_argument(
        "--output", type=str, default=str(paths.profiles_dir() / "ram_profiles.json")
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.1,
        help="Safety margin multiplier (default 1.1 = 10%%)",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--compile-mode",
        default=DEFAULT_COMPILE_MODE,
        choices=COMPILE_MODES,
        help="torch.compile mode for the compiled measurements: the one the "
        f"runs will use (default: {DEFAULT_COMPILE_MODE})",
    )
    parser.add_argument(
        "--n", type=int, default=3, help="Number of simultaneous processes to profile"
    )
    parser.add_argument(
        "--no-mps",
        action="store_true",
        help="Skip the MPS-client pass (it starts the MPS daemon and sets the "
        "GPU to EXCLUSIVE_PROCESS; if that fails the pass is skipped anyway). "
        "Without it the MPS fields are missing and the mp executor runs the "
        "pairs unestimated.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        metavar="MODEL__DATASET",
        help="Only profile this key, e.g. mobilenet_v3_small__cifar100",
    )
    # A pair you can run is a pair you can profile. The configs above are read
    # off the experiment catalogue, so a model and dataset used only in an
    # ad-hoc `fugue run --model X --dataset Y` had nothing to match and could
    # never be measured — which left it permanently unestimated.
    adhoc = parser.add_argument_group("a pair that is in no experiment")
    adhoc.add_argument("--model", type=str, default=None, help="Model name.")
    adhoc.add_argument("--dataset", type=str, default=None, help="Dataset name.")
    adhoc.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size to profile at (default: 128). Profile the largest you "
        "will run: the estimate divides memory measured at this size.",
    )
    adhoc.add_argument("--lr", type=float, default=0.01)
    adhoc.add_argument(
        "--task", type=str, default="classification", help="Task of the pair."
    )
    adhoc.add_argument("--amp", action="store_true", help="Profile under AMP.")
    return parser


def _measure_subprocesses(
    configs: list[dict[str, Any]],
    args: argparse.Namespace,
    profiles: dict[str, dict[str, Any]],
    host: dict[str, Any],
    with_margin: Callable[[float | None], int | None],
) -> None:
    """Phase 1: plain subprocesses — RAM, tensors, process VRAM, worker RAM."""
    MPSExecutor.setup_env()
    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"
        print(f"  [{i + 1}/{len(configs)}] {key} (bs={cfg['batch_size']})")

        print("    MPS base    ... ", end="", flush=True)
        r = profile_subprocess_n(cfg, args.gpu, n=args.n, compile_=False)
        ram = math.ceil(r["ram_first_mb"] * args.margin)
        ram_m = math.ceil(r["ram_marginal_mb"] * args.margin)
        vram = math.ceil(r["vram_peak_mb"] * args.margin)
        print(
            f"RAM first={ram}MB  marginal={ram_m}MB  VRAM={vram}MB  costs={r['costs_mb']}"
        )

        print("    MPS compiled... ", end="", flush=True)
        rc = profile_subprocess_n(
            cfg, args.gpu, n=args.n, compile_=True, compile_mode=args.compile_mode
        )
        ram_c = math.ceil(rc["ram_first_mb"] * args.margin)
        ram_mc = math.ceil(rc["ram_marginal_mb"] * args.margin)
        print(f"RAM first={ram_c}MB  marginal={ram_mc}MB  costs={rc['costs_mb']}")

        profiles[key] = {
            "vram_mb": vram,
            # What was measured, and by how much the stored budget exceeds it.
            # `vram_mb` is a provisioning figure — the peak with a safety
            # margin, rounded up — which is right for deciding how many jobs
            # fit and wrong for reporting what a job costs. Without these two
            # fields a reader of the file cannot tell one from the other.
            "vram_peak_mb": round(r["vram_peak_mb"], 1),
            "margin": args.margin,
            "ram_mb": ram,
            "ram_mb_marginal": ram_m,
            "ram_mb_compiled": ram_c,
            "ram_mb_marginal_compiled": ram_mc,
            # Which mode the compiled figures were measured in, and the VRAM
            # peak it reached. Informational: the estimator budgets VRAM from
            # the eager `vram_mb` for compiled jobs too. Profiles from before
            # these keys were measured with torch.compile's default mode.
            "compile_mode": args.compile_mode,
            "vram_peak_mb_compiled": round(rc["vram_peak_mb"], 1),
        }
        # What a process with its own CUDA context holds outside the
        # allocator (Ray actors, the unified model's one process), eager and
        # compiled: a compiled run also loads Triton/Inductor modules there.
        # Left out when NVML could not attribute memory to the process: a
        # missing field leaves the pair unestimated, a zero would not.
        for field_name, result in (
            ("vram_process_mb", r),
            ("vram_process_compiled_mb", rc),
        ):
            measured = with_margin(result["vram_process_mb"])
            if measured is None:
                print(f"    [warn] NVML did not attribute memory: no {field_name}")
            else:
                profiles[key][field_name] = measured
                print(f"    {field_name} = {measured}MB")

        # RAM per DataLoader worker: a machine cost, kept as the largest seen
        # over the pairs measured (a filtered run can only raise it).
        print("    DataLoader worker RAM ... ", end="", flush=True)
        worker_mb = with_margin(profile_worker_ram(cfg))
        print(f"{worker_mb}MB/worker")
        if worker_mb is not None:
            host["ram_worker_mb"] = max(worker_mb, host.get("ram_worker_mb") or 0)


def _measure_mps_clients(
    configs: list[dict[str, Any]],
    args: argparse.Namespace,
    profiles: dict[str, dict[str, Any]],
    host: dict[str, Any],
    with_margin: Callable[[float | None], int | None],
) -> None:
    """Phase 1b: the same processes as MPS clients, and the server's VRAM."""
    if args.no_mps:
        print("\n[skip] MPS-client pass (--no-mps): no MPS fields written")
        return
    print("\n--- MPS client profiling (daemon started by the profiler) ---\n")
    measured = profile_mps_clients(configs, args.gpu, args.compile_mode)
    if measured is None:
        print("  No MPS fields written: the mp executor runs these pairs unestimated.")
        return
    clients, server = measured
    for key, fields in clients.items():
        for label, field_name in (
            ("eager", "vram_process_mps_mb"),
            ("compiled", "vram_process_mps_compiled_mb"),
        ):
            mb = with_margin(fields.get(label))
            print(f"  {key}: {field_name} = {mb}MB")
            if mb is not None:
                profiles[key][field_name] = mb
    server_mb = with_margin(server)
    if server_mb is None:
        print("  [warn] the MPS server was never listed by NVML: no vram_mps_server_mb")
    else:
        host["vram_mps_server_mb"] = max(server_mb, host.get("vram_mps_server_mb") or 0)
        print(f"  {HOST_KEY}.vram_mps_server_mb = {host['vram_mps_server_mb']}MB")


def _measure_ray(
    configs: list[dict[str, Any]],
    args: argparse.Namespace,
    profiles: dict[str, dict[str, Any]],
    host: dict[str, Any],
    with_margin: Callable[[float | None], int | None],
) -> None:
    """Phase 2: Ray's head node, then each pair inside real actors."""
    RayExecutor.setup_env()
    print("\n--- Ray head node ---\n")
    host["ram_ray_head_mb"] = with_margin(profile_ray_head())
    print(f"  {HOST_KEY}.ram_ray_head_mb = {host['ram_ray_head_mb']}MB")
    print("\n--- Ray actor profiling ---\n")
    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"
        print(f"  [{i + 1}/{len(configs)}] {key}")

        print("    Ray base    ... ", end="", flush=True)
        r = profile_ray_actor_n(cfg, args.gpu, n=args.n, compile_=False)
        ram_ray = math.ceil(r["ram_first_mb"] * args.margin)
        ram_ray_m = math.ceil(r["ram_marginal_mb"] * args.margin)
        init_mb = r.get("ram_ray_init_mb", 0)
        print(
            f"RAM first={ram_ray}MB  marginal={ram_ray_m}MB  (init={init_mb:.0f}MB)  costs={r['costs_mb']}"
        )

        # Ray compiled: use concurrent measurement — n actors train simultaneously
        # so the peak captures coexisting .so files, triton daemons, and
        # activation memory from parallel backward passes.
        # per_actor = (baseline − min_MemAvailable_during_concurrent_training) / n
        print("    Ray compiled... ", end="", flush=True)
        rc = profile_ray_concurrent(
            cfg, args.gpu, n=args.n, compile_=True, compile_mode=args.compile_mode
        )
        ram_ray_c = math.ceil(rc["ram_per_actor_mb"] * args.margin)
        print(
            f"RAM per_actor={ram_ray_c}MB  (total_drop={rc['total_drop_mb']:.0f}MB, n={rc['n_actors']})"
        )

        # Invariant: Ray actor cost >= subprocess cost.
        # Ray-base first is unreliable (head keeps libs in RSS after drop_caches),
        # so clamp it to the subprocess floor.
        # Ray-compiled uses concurrent measurement — no clamping needed, it
        # measures the true concurrent peak directly.
        # Every ram_mb_ray* figure is the whole actor — its Python process,
        # Ray's core worker and the job — because its baseline is taken after
        # ray.init and before the actor starts. Only the head is apart.
        profiles[key]["ram_mb_ray"] = max(ram_ray, profiles[key]["ram_mb"])
        profiles[key]["ram_mb_ray_marginal"] = max(
            ram_ray_m, profiles[key]["ram_mb_marginal"]
        )
        profiles[key]["ram_mb_ray_compiled"] = max(
            ram_ray_c, profiles[key]["ram_mb_compiled"]
        )
        profiles[key]["ram_mb_ray_marginal_compiled"] = (
            None  # not used: executor forces uniform for compiled Ray
        )


def _print_summary(
    gpu_key: str, profiles: dict[str, dict[str, Any]], host: dict[str, Any]
) -> None:
    print(f"\n=== {gpu_key} ===")
    print(
        f"\n{'Key':<35} {'VRAM':>5} {'MPS-1st':>8} {'MPS-mrg':>8} {'MPS(c)-1st':>11} {'MPS(c)-mrg':>11}"
        f" {'Ray-1st':>8} {'Ray-mrg':>8} {'Ray(c)-1st':>11} {'Ray(c)-mrg':>11}"
    )
    print("-" * 120)
    for k, p in profiles.items():
        if k == HOST_KEY or "ram_mb_marginal_compiled" not in p:
            continue
        print(
            f"{k:<35} {p['vram_mb']:>4}M"
            f" {p['ram_mb']:>7}M {p['ram_mb_marginal']:>7}M"
            f" {p['ram_mb_compiled']:>10}M {p['ram_mb_marginal_compiled']:>10}M"
            f" {p.get('ram_mb_ray', 0):>7}M {p.get('ram_mb_ray_marginal', 0):>7}M"
            f" {p.get('ram_mb_ray_compiled', 0):>10}M {p.get('ram_mb_ray_marginal_compiled') or '-':>10}"
        )
    print(f"\n{HOST_KEY}: {host}")


def main(argv: Sequence[str] | None = None) -> None:
    """
    Main entry point for profiling resources.

    For each (model, dataset) config, launches 3 processes sequentially (each
    staying alive) and measures incremental MemAvailable drops.  This separates
    the cold page-cache cost (ram_mb / ram_mb_ray — first process) from the
    warm marginal cost (ram_mb_marginal / ram_mb_ray_marginal — subsequent
    processes).  The estimator uses N = 1 + floor((RAM - first) / marginal).
    """
    args = build_parser().parse_args(argv)

    configs = select_configs(args)
    if not torch.cuda.is_available():
        raise SystemExit(
            "fugue profile: measuring what a workload costs needs a CUDA GPU — "
            "it reads VRAM and host RAM while the model actually trains. "
            "Without one, run unprofiled: every job at once, or cap it with "
            "--max-parallel."
        )
    gpu_name = torch.cuda.get_device_name(args.gpu)
    gpu_key = HardwareInfo.get_gpu_key(args.gpu)

    print(
        f"GPU: {gpu_name} (key={gpu_key}) | Configs: {len(configs)} "
        f"| Margin: {args.margin:.0%} | N={args.n}"
    )
    print("Phase 1: subprocess profiler — 3-process incremental, worker RAM")
    print("Phase 1b: the same processes as MPS clients (unless --no-mps)")
    print("Phase 2: Ray head node, then 3-actor incremental\n")

    # Load existing profiles so a partial run (e.g. --filter) merges into
    # the file instead of overwriting unrelated entries.  The file is nested
    # by GPU key: { "nvidia-t4": { "model__dataset": {...} }, ... }.
    all_profiles: dict[str, dict[str, dict[str, Any]]] = {}
    output_path = Path(args.output)
    if output_path.exists():
        with output_path.open("r") as f:
            all_profiles = json.load(f)
    profiles: dict[str, dict[str, Any]] = all_profiles.setdefault(gpu_key, {})
    host: dict[str, Any] = profiles.setdefault(HOST_KEY, {})

    def _with_margin(mb: float | None) -> int | None:
        return None if mb is None else math.ceil(mb * args.margin)

    def _save() -> None:
        all_profiles[gpu_key] = profiles
        # The directory may not exist yet: it holds what you define and
        # measure, and measuring is often the first thing that puts anything
        # in it.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(all_profiles, f, indent=2)

    # Saved after each phase, and on the way out of a failure: a later phase
    # failing (MPS, Ray) must not throw away what the earlier ones measured.
    try:
        _measure_subprocesses(configs, args, profiles, host, _with_margin)
        _save()
        _measure_mps_clients(configs, args, profiles, host, _with_margin)
        _save()
        _measure_ray(configs, args, profiles, host, _with_margin)
    finally:
        _save()

    _print_summary(gpu_key, profiles, host)
    print(f"\nSaved: {args.output} (under key {gpu_key!r})")
