"""MPS multiprocessing execution strategy."""

from __future__ import annotations

import contextlib
import gc
import multiprocessing as mp
import os
import queue as _queue
import shutil
import subprocess
import time
from typing import Any

from core.executors.base import ExecutionStrategy
from helpers.hardware import GPUMonitor
from helpers.training import JobSpec, TrainingManager

# nvidia-cuda-mps-server may live in /usr/sbin which is not always in PATH
_MPS_SBIN = "/usr/sbin"


class MPSExecutor(ExecutionStrategy):
    """Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing."""

    @staticmethod
    def setup_env() -> None:
        """Configure PyTorch and TorchInductor env vars for multi-process MPS execution.

        Sets memory fragmentation mitigation and shared compilation cache so that
        concurrent MPS workers don't each recompile from scratch. Call this before
        spawning worker subprocesses (or at the top of each worker).
        """
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
        os.environ.setdefault(
            "TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor")
        )

    @staticmethod
    def _mp_worker(
        job: JobSpec,
        gpu_index: int,
        seed: int,
        num_workers: int | None,
        eff_parallel: int,
        out_q: mp.Queue,
    ) -> None:
        """
        Worker process: train one job and send result to queue.

        Args:
            job: JobSpec instance to train
            gpu_index: CUDA device index
            seed: Random seed for this job
            num_workers: Number of DataLoader workers
            eff_parallel: Number of concurrent MPS clients (used to set SM thread percentage)
            out_q: Queue for sending results back to parent
        """
        try:
            MPSExecutor.setup_env()
            os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(100 // eff_parallel)
            res = TrainingManager.train_one(
                job,
                gpu_index=gpu_index,
                seed=seed,
                num_workers=num_workers,
                monitor_gpu=False,
            )
            out_q.put(("ok", res))
        except Exception as e:
            out_q.put(("err", {"job_id": job.job_id, "error": repr(e)}))

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing.
        Concurrency and DataLoader workers are jointly optimised via optimize_cluster_layout.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        if not jobs:
            raise ValueError("No jobs to execute")
        group_id = self.new_group_id()
        mps_was_started = False

        # MPS wants the GPU in EXCLUSIVE_PROCESS: that is what forces every
        # client through the server. Under DEFAULT, a client that cannot reach
        # it silently gets its own context and runs time-sliced — the run
        # finishes, looks plausible, and lands in the CSV labelled as MPS.
        previous_mode = MPSManager.compute_mode(gpu_index)
        mode_changed = False
        if previous_mode is None:
            print(
                "Warning: could not read the GPU compute mode; if it is not "
                "EXCLUSIVE_PROCESS, clients that fail to reach the MPS server "
                "will fall back to time-slicing without saying so."
            )
        elif previous_mode != "EXCLUSIVE_PROCESS":
            if MPSManager.set_compute_mode(gpu_index, "EXCLUSIVE_PROCESS"):
                mode_changed = True
                print(
                    f"GPU {gpu_index} compute mode: {previous_mode} -> "
                    "EXCLUSIVE_PROCESS (restored on exit)"
                )
            else:
                print(
                    f"Warning: GPU {gpu_index} is in {previous_mode} and it "
                    "could not be set to EXCLUSIVE_PROCESS (needs root). The "
                    "run continues, but a client that fails to reach the MPS "
                    "server will fall back to time-slicing silently. The mode "
                    "in effect is recorded in gpu_compute_mode."
                )

        if MPSManager.start(gpu_index=gpu_index):
            mps_was_started = True
        else:
            raise RuntimeError("MPS start failed, aborting multiprocessing execution")

        # Jointly optimise parallel jobs and DataLoader workers for this hardware
        K = len(jobs)
        budget = self.profile_budget(jobs)
        vram_per_job, ram_per_job, ram_marginal = budget or (None, None, None)
        eff_parallel, effective_nw = self._resolve_layout(
            K=K,
            gpu_index=gpu_index,
            vram_mb=vram_per_job,
            ram_mb=ram_per_job,
            ram_marginal_mb=ram_marginal,
        )
        if eff_parallel < K:
            print(f"  [INFO] Pooling {K} jobs with max_parallel={eff_parallel}")

        try:
            # Use spawn context to avoid inheriting CUDA state
            ctx = mp.get_context("spawn")
            q: mp.Queue = ctx.Queue()

            # Group-level GPU monitor (device-wide metrics for the whole group)
            group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
            group_mon.start()

            # Measure wall-clock time for entire parallel group
            t0 = time.perf_counter()

            results: list[dict[str, Any]] = []

            # Pool: stream jobs through eff_parallel concurrent slots.
            # A new process is launched as soon as any slot frees up,
            # eliminating the idle time caused by batch-level stragglers.
            pending = list(enumerate(jobs))  # (seed_offset, job)
            launched = 0
            all_procs: list[mp.context.SpawnProcess] = []
            running_procs: list[mp.context.SpawnProcess] = []

            def _launch(idx: int) -> None:
                nonlocal launched
                i, job = pending[idx]
                p = ctx.Process(
                    target=self._mp_worker,
                    args=(job, gpu_index, seed + i, effective_nw, eff_parallel, q),
                )
                p.start()
                all_procs.append(p)
                running_procs.append(p)
                launched += 1

            # Seed the pool
            while launched < min(eff_parallel, K):
                _launch(launched)

            while len(results) < K:
                try:
                    tag, payload = q.get(timeout=1.0)
                    results.append(payload)
                    # Prune finished processes and fill the freed slot
                    running_procs[:] = [p for p in running_procs if p.is_alive()]
                    if launched < K:
                        _launch(launched)
                except _queue.Empty:
                    running_procs[:] = [p for p in running_procs if p.is_alive()]
                    if not running_procs:
                        # All active processes died; drain any remaining results
                        while True:
                            try:
                                _, payload = q.get_nowait()
                                results.append(payload)
                            except _queue.Empty:
                                break
                        break

            for p in all_procs:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1)

            gc.collect()

            T_group = time.perf_counter() - t0
            group_mon.stop()
            gpu_group = group_mon.summary()

            group_metrics = self._build_group_metrics(
                group_id,
                self.slug,
                results,
                T_group,
                K,
                gpu_group,
                eff_parallel,
                effective_nw,
                compile=jobs[0].compile if jobs else False,
            )
            return results, group_metrics
        finally:
            if mps_was_started:
                MPSManager.stop()
            # Leaving the GPU in EXCLUSIVE_PROCESS would break the next run of
            # any executor that opens one context per worker.
            if mode_changed and previous_mode:
                if MPSManager.set_compute_mode(gpu_index, previous_mode):
                    print(f"GPU {gpu_index} compute mode restored to {previous_mode}")
                else:
                    print(
                        f"Warning: GPU {gpu_index} could not be restored to "
                        f"{previous_mode} and is still in EXCLUSIVE_PROCESS. "
                        f"Run: nvidia-smi -i {gpu_index} -c {previous_mode}"
                    )


class MPSManager:
    """
    Manages CUDA MPS daemon lifecycle.
    """

    PIPE_DIR = "/tmp/mps_pipe"
    LOG_DIR = "/tmp/mps_log"

    @staticmethod
    def _ensure_path() -> None:
        """
        Make sure /usr/sbin is in PATH so the control daemon can find nvidia-cuda-mps-server.
        """
        path = os.environ.get("PATH", "")
        if _MPS_SBIN not in path.split(os.pathsep):
            os.environ["PATH"] = f"{_MPS_SBIN}{os.pathsep}{path}"

    @staticmethod
    def compute_mode(gpu_index: int = 0) -> str | None:
        """
        Read the GPU's compute mode.

        Args:
            gpu_index: CUDA device index to query

        Returns:
            One of ``DEFAULT``, ``EXCLUSIVE_PROCESS``, ``PROHIBITED``, or None
            when it cannot be read
        """
        from helpers.hardware import gpu_compute_mode

        return gpu_compute_mode(gpu_index)

    @staticmethod
    def set_compute_mode(gpu_index: int, mode: str) -> bool:
        """
        Set the GPU's compute mode.

        This is machine-global and needs root, so it is attempted plainly first
        and then through a non-interactive sudo — never an interactive one,
        which would hang a batch run on a password prompt.

        Args:
            gpu_index: CUDA device index to change
            mode: Target mode, e.g. ``EXCLUSIVE_PROCESS`` or ``DEFAULT``

        Returns:
            True if the mode was set, False otherwise
        """
        base = ["nvidia-smi", "-i", str(gpu_index), "-c", mode]
        for cmd in (base, ["sudo", "-n", *base]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    return True
            except Exception:
                continue
        return False

    @staticmethod
    def is_running() -> bool:
        """
        Check if MPS control daemon is currently running.

        Returns:
            True if MPS daemon is running, False otherwise
        """
        try:
            result = subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps-control"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def start(
        gpu_index: int = 0, timeout: float = 10.0, force_restart: bool = False
    ) -> bool:
        """
        Start MPS daemon if not already running. Ensures /usr/sbin is in PATH, sets CUDA_VISIBLE_DEVICES, cleans up stale directories, and launches the daemon.

        Args:
            gpu_index: CUDA device index to target
            timeout: Maximum time in seconds to wait for daemon to be ready
            force_restart: If False (default), skip restart when daemon and control socket are both healthy

        Returns:
            True if started successfully or already running, False otherwise
        """
        MPSManager._ensure_path()

        control_sock = os.path.join(MPSManager.PIPE_DIR, "control")
        daemon_healthy = MPSManager.is_running() and os.path.exists(control_sock)
        if daemon_healthy and not force_restart:
            return True
        if MPSManager.is_running():
            MPSManager.stop()
            time.sleep(1)

        try:
            # Clean stale sockets / logs
            for d in (MPSManager.PIPE_DIR, MPSManager.LOG_DIR):
                if os.path.exists(d):
                    shutil.rmtree(d, ignore_errors=True)
                os.makedirs(d, exist_ok=True)

            # Required environment for daemon AND future child processes
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPSManager.PIPE_DIR
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = MPSManager.LOG_DIR

            # Start daemon
            subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                check=True,
                capture_output=True,
            )

            # Wait until the control socket appears (daemon is ready to accept)
            deadline = time.time() + timeout
            control_sock = os.path.join(MPSManager.PIPE_DIR, "control")
            while time.time() < deadline:
                if os.path.exists(control_sock):
                    break
                time.sleep(0.2)
            else:
                print("Warning: MPS control socket did not appear in time")
                return False

            # Small extra wait for the daemon to be fully ready
            time.sleep(1)

            print("MPS started successfully")
            return True

        except Exception as e:
            print(f"Failed to start MPS: {e}")
            return False

    @staticmethod
    def stop() -> bool:
        """
        Stop MPS daemon if running.

        Returns:
            True if stopped successfully or not running, False otherwise
        """
        if not MPSManager.is_running():
            return True

        MPSManager._ensure_path()
        env = os.environ.copy()
        env.setdefault("CUDA_MPS_PIPE_DIRECTORY", MPSManager.PIPE_DIR)

        # Terminate the server process first so it stops accepting connections;
        # then the control daemon can exit cleanly without waiting on active clients.
        try:
            subprocess.run(
                ["pkill", "-TERM", "-f", "nvidia-cuda-mps-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.5)
        except Exception:
            pass

        # Send quit command; TimeoutExpired is not fatal — the daemon may still exit
        try:
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input=b"quit\n",
                capture_output=True,
                env=env,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            pass  # quit was sent; daemon is slow to acknowledge
        except Exception as e:
            print(f"MPS quit command failed: {e}")

        # Wait up to 10 s for the daemon to exit
        for _ in range(20):
            if not MPSManager.is_running():
                print("MPS stopped successfully")
                return True
            time.sleep(0.5)

        # Force kill as last resort
        print("MPS did not stop gracefully, force-killing")
        with contextlib.suppress(Exception):
            subprocess.run(
                ["pkill", "-f", "nvidia-cuda-mps"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        time.sleep(1)
        return not MPSManager.is_running()
