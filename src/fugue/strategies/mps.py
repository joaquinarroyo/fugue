"""MPS: one spawned process per job, all of them clients of one MPS server.

Laid out like every strategy file: 1. the dispatcher, 2. the trainer, 3. the
transport to the process that trains, 4. the strategy's own pieces (the
compute mode and the MPS daemon).
"""

from __future__ import annotations

import contextlib
import gc
import multiprocessing as mp
import os
import queue as _queue
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, Any

from fugue.helpers.hardware import GPUMonitor, gpu_compute_mode
from fugue.strategies.base import Dispatcher
from fugue.training.trainer import JobSpec, Trainer, Unit, UnitOptions
from fugue.training.worker import run_unit

if TYPE_CHECKING:
    from fugue.core.workloads import WorkloadStrategy

# ── 1. Dispatcher ────────────────────────────────────────────────────────────


class MPSDispatcher(Dispatcher):
    """Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing."""

    # The layout charges each client the generic per-process cost, as if it
    # had a CUDA context of its own. That overestimates a client, which uses
    # the server's context, and leaves the server's own VRAM (one per group)
    # to the safety margin. Overriding `process_vram_field(_compiled)` and
    # `group_vram_mb` with a measured cost is the way to tighten it.

    @staticmethod
    def setup_env() -> None:
        """Configure PyTorch and TorchInductor env vars for multi-process MPS execution.

        Sets memory fragmentation mitigation and shared compilation cache so that
        concurrent MPS workers don't each recompile from scratch. Call this before
        spawning worker subprocesses (or at the top of each worker).
        """
        from fugue.helpers.runtime_env import setup_process_env

        setup_process_env()

    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        *,
        workload: WorkloadStrategy | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing.
        Concurrency and DataLoader workers come from :meth:`plan`.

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

        with exclusive_process(gpu_index):
            return self._execute_under_mps(jobs, gpu_index, seed, group_id)

    def _execute_under_mps(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        group_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Body of :meth:`dispatch`, with the compute mode already arranged."""
        # Built before MPS starts, so the server it brings is the group's.
        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        MPSManager.refuse_a_shared_daemon()
        all_procs: list[mp.context.SpawnProcess] = []
        try:
            if not MPSManager.start(gpu_index=gpu_index):
                raise RuntimeError(
                    "MPS start failed, aborting multiprocessing execution"
                )

            # Jointly optimise parallel jobs and DataLoader workers for this
            # hardware
            K = len(jobs)
            layout = self.plan(jobs, self.budget(gpu_index))
            eff_parallel, effective_nw = layout.units, layout.workers
            if eff_parallel < K:
                print(f"  [INFO] Pooling {K} jobs with max_parallel={eff_parallel}")

            # Use spawn context to avoid inheriting CUDA state
            ctx = mp.get_context("spawn")
            q: mp.Queue = ctx.Queue()

            # Group-level GPU monitor (device-wide metrics for the whole group)
            group_mon.start()

            # Measure wall-clock time for entire parallel group
            t0 = time.perf_counter()

            results: list[dict[str, Any]] = []

            # Pool: stream jobs through eff_parallel concurrent slots.
            # A new process is launched as soon as any slot frees up,
            # eliminating the idle time caused by batch-level stragglers.
            pending = list(enumerate(jobs))  # (seed_offset, job)
            launched = 0
            running_procs: list[mp.context.SpawnProcess] = []

            def _launch(idx: int) -> None:
                nonlocal launched
                i, job = pending[idx]
                p = ctx.Process(
                    target=_spawn_target,
                    args=(
                        self.slug,
                        Unit(job, seed + i),
                        UnitOptions(gpu_index=gpu_index, num_workers=effective_nw),
                        eff_parallel,
                        q,
                    ),
                )
                p.start()
                all_procs.append(p)
                running_procs.append(p)
                launched += 1

            # Seed the pool
            while launched < min(eff_parallel, K):
                _launch(launched)

            # The tag is the whole point of the protocol: a worker that raised
            # puts ("err", {...}) and one that trained puts ("ok", res). Both
            # used to be appended to `results` unread, and nothing downstream
            # could tell them apart — `Dispatcher.aggregate` sums
            # `total_samples` with a default of 0, so a crashed job contributed
            # nothing to the numerator while the group's wall clock kept the
            # full denominator. The row that came out looked like a slow group
            # rather than a failed one, `run()` still returned 0, and
            # `--resume` counted the cell as done.
            failures: list[dict[str, Any]] = []

            def _record(tag: str, payload: dict[str, Any]) -> None:
                (results if tag == "ok" else failures).append(payload)

            while len(results) + len(failures) < K:
                try:
                    _record(*q.get(timeout=1.0))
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
                                _record(*q.get_nowait())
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

            # A group that did not finish does not get a group row. Everything
            # derived from one — throughput, energy per sample, the resume
            # bookkeeping — is only meaningful over K completed jobs, and the
            # second way to get here is worse than a raised exception: workers
            # killed without reporting (OOM killer, segfault) leave the loop
            # through `not running_procs` with fewer results than jobs, and the
            # row went out claiming the full K anyway.
            missing = K - len(results)
            if missing:
                reasons = (
                    "; ".join(
                        f"{f.get('job_id', '?')}: {f.get('error', 'died without reporting')}"
                        for f in failures
                    )
                    or "no worker reported"
                )
                raise RuntimeError(
                    f"MPS group {group_id}: {missing} of {K} jobs did not complete "
                    f"({reasons})"
                )

            return results, self.finish(
                jobs,
                results,
                group_id=group_id,
                T_group=T_group,
                units=eff_parallel,
                workers=effective_nw,
                gpu_group=gpu_group,
                K=K,
            )
        finally:
            group_mon.stop()
            # Before the server they are clients of, and before this process
            # exits, which waits for them without a limit.
            _stop_workers(all_procs)
            MPSManager.stop()


# ── 2. Trainer ───────────────────────────────────────────────────────────────


class MPSTrainer(Trainer):
    """The common path, unchanged: each MPS client trains one job exactly as
    the baseline does. What differs is only where it runs (see
    :class:`MPSDispatcher`)."""


# ── 3. Transport ─────────────────────────────────────────────────────────────


def _spawn_target(
    slug: str, unit: Unit, opts: UnitOptions, eff_parallel: int, out_q: mp.Queue
) -> None:
    """A spawned MPS client: set the process up as a client, train, report."""
    try:
        MPSDispatcher.setup_env()
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(100 // eff_parallel)
        out_q.put(("ok", run_unit(slug, unit, opts)))
    except Exception as e:
        out_q.put(("err", {"job_id": unit.job.job_id, "error": repr(e)}))


# ── 4. The strategy's own pieces ─────────────────────────────────────────────

# nvidia-cuda-mps-server may live in /usr/sbin which is not always in PATH
_MPS_SBIN = "/usr/sbin"


#: Modes ``nvidia-smi -c`` accepts, and therefore the only ones we can promise
#: to put back. ``UNKNOWN`` (a driver returning an NVML constant we do not map)
#: and the deprecated ``EXCLUSIVE_THREAD`` do not round-trip: switching away
#: from one would strand the GPU in EXCLUSIVE_PROCESS with no way back.
_RESTORABLE = ("DEFAULT", "EXCLUSIVE_PROCESS", "PROHIBITED")


@contextlib.contextmanager
def exclusive_process(gpu_index: int) -> Iterator[None]:
    """
    Put the GPU in EXCLUSIVE_PROCESS for the duration, and put it back.

    That mode is what forces every client through the MPS server. Under
    DEFAULT a client that cannot reach it silently gets its own context and
    runs time-sliced: the run finishes, looks plausible, and lands in the CSV
    labelled as MPS. Under EXCLUSIVE_PROCESS the same client fails loudly.

    A context manager rather than two calls around a body, because the body
    can raise before reaching them — and a GPU left in EXCLUSIVE_PROCESS is
    not merely untidy: the next run reads that as the mode to restore, so
    nothing ever puts it back, and every later executor that opens one context
    per worker fails.

    Args:
        gpu_index: CUDA device index to arrange

    Raises:
        RuntimeError: if the GPU is PROHIBITED, which is a refusal to honour,
            not a mode to negotiate
    """
    previous = gpu_compute_mode(gpu_index)

    if previous == "PROHIBITED":
        raise RuntimeError(
            f"GPU {gpu_index} compute mode is PROHIBITED: someone locked this "
            "device out of compute use. Refusing to override it."
        )

    changed = False
    if previous is None:
        print(
            "Warning: could not read the GPU compute mode. If it is not "
            "EXCLUSIVE_PROCESS, clients that fail to reach the MPS server will "
            "fall back to time-slicing without saying so."
        )
    elif previous not in _RESTORABLE:
        print(
            f"Warning: GPU {gpu_index} is in {previous}, which nvidia-smi "
            "cannot set back. Leaving it alone rather than stranding it in "
            "EXCLUSIVE_PROCESS."
        )
    elif previous != "EXCLUSIVE_PROCESS":
        ok, why = MPSManager.set_compute_mode(gpu_index, "EXCLUSIVE_PROCESS")
        if ok:
            changed = True
            print(
                f"GPU {gpu_index} compute mode: {previous} -> EXCLUSIVE_PROCESS "
                "(restored on exit)"
            )
        else:
            print(
                f"Warning: GPU {gpu_index} is in {previous} and could not be "
                f"set to EXCLUSIVE_PROCESS: {why}. The run continues, but a "
                "client that fails to reach the MPS server will fall back to "
                "time-slicing silently. The mode in effect is recorded in the "
                "gpu_compute_mode column."
            )

    try:
        yield
    finally:
        if changed and previous:
            ok, why = MPSManager.set_compute_mode(gpu_index, previous)
            if ok:
                print(f"GPU {gpu_index} compute mode restored to {previous}")
            else:
                print(
                    f"Warning: GPU {gpu_index} is still in EXCLUSIVE_PROCESS "
                    f"({why}). Run: nvidia-smi -i {gpu_index} -c {previous}"
                )


def _stop_workers(procs: Sequence[BaseProcess], grace: float = 5.0) -> None:
    """End every worker still alive. None is, when the group finished."""
    alive = [p for p in procs if p.is_alive()]
    for p in alive:
        p.terminate()
    deadline = time.monotonic() + grace
    for p in alive:
        p.join(timeout=max(0.0, deadline - time.monotonic()))
        if p.is_alive():
            p.kill()
            p.join(timeout=grace)


class MPSManager:
    """
    Manages CUDA MPS daemon lifecycle.
    """

    PIPE_DIR = "/tmp/mps_pipe"
    LOG_DIR = "/tmp/mps_log"
    #: In PIPE_DIR while a daemon of ours is up: the pid of the run that
    #: started it, then the daemon's.
    OWNER_FILE = "fugue_owner"

    @staticmethod
    def _ensure_path() -> None:
        """
        Make sure /usr/sbin is in PATH so the control daemon can find nvidia-cuda-mps-server.
        """
        path = os.environ.get("PATH", "")
        if _MPS_SBIN not in path.split(os.pathsep):
            os.environ["PATH"] = f"{_MPS_SBIN}{os.pathsep}{path}"

    @staticmethod
    def set_compute_mode(gpu_index: int, mode: str) -> tuple[bool, str]:
        """
        Set the GPU's compute mode.

        This is machine-global and needs root, so it is attempted plainly first
        and then through a non-interactive sudo — never an interactive one,
        which would hang a batch run on a password prompt.

        Args:
            gpu_index: CUDA device index to change
            mode: Target mode, e.g. ``EXCLUSIVE_PROCESS`` or ``DEFAULT``

        Returns:
            ``(True, "")`` when set; ``(False, reason)`` otherwise, where the
            reason is whatever nvidia-smi said. Blaming root for what is
            usually "In use by another client" sends people to fix the wrong
            thing.
        """
        base = ["nvidia-smi", "-i", str(gpu_index), "-c", mode]
        reason = "nvidia-smi produced no output"
        for cmd in (base, ["sudo", "-n", *base]):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    return True, ""
                reason = (r.stderr or r.stdout).strip() or f"exit {r.returncode}"
            except FileNotFoundError:
                return False, f"{cmd[0]} not found"
            except Exception as e:  # timeout, permissions, anything else
                reason = str(e)
        return False, reason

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
    def _daemon_pids() -> set[int]:
        """The pids of the control daemons running now."""
        try:
            out = subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps-control"],
                capture_output=True,
                text=True,
            ).stdout
            return {int(pid) for pid in out.split()}
        except Exception:
            return set()

    @staticmethod
    def orphaned() -> bool:
        """Whether the daemon was left behind by a fugue run that is gone.

        True only when a run of ours signed for the daemon that is running,
        and for no other, and that run no longer exists, i.e. it was killed
        before it could stop its daemon.
        """
        try:
            path = os.path.join(MPSManager.PIPE_DIR, MPSManager.OWNER_FILE)
            with open(path) as fh:
                run, *signed = (int(pid) for pid in fh.read().split())
        except (OSError, ValueError):
            return False
        running = MPSManager._daemon_pids()
        if not running or not running <= set(signed):
            return False
        try:
            os.kill(run, 0)
        except ProcessLookupError:
            return True
        except OSError:
            pass
        return False

    @staticmethod
    def refuse_a_shared_daemon() -> None:
        """Raise when a daemon is running that is not this run's to use.

        Another run's, or one somebody started by hand. Sharing it would put
        foreign clients in the measurement, and stopping it afterwards would
        take it away from whoever it belongs to. One a dead run of ours left
        behind is neither, and :meth:`start` reuses or replaces it.
        """
        if MPSManager.is_running() and not MPSManager.orphaned():
            raise RuntimeError(
                "An MPS daemon that this run did not start is already running. "
                "Wait for the run that uses it or, if nothing does, stop it: "
                "echo quit | nvidia-cuda-mps-control (with "
                "CUDA_MPS_PIPE_DIRECTORY set to its pipe directory; fugue's "
                f"is {MPSManager.PIPE_DIR})"
            )

    @staticmethod
    def _sign() -> None:
        path = os.path.join(MPSManager.PIPE_DIR, MPSManager.OWNER_FILE)
        with open(path, "w") as fh:
            fh.write(" ".join(map(str, [os.getpid(), *MPSManager._daemon_pids()])))

    @staticmethod
    def _unsign() -> None:
        """Forget the daemon once it is gone, so that nobody else's is taken
        for it later."""
        with contextlib.suppress(OSError):
            os.remove(os.path.join(MPSManager.PIPE_DIR, MPSManager.OWNER_FILE))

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
            with contextlib.suppress(OSError):
                MPSManager._sign()
            # The daemon may come from another process, so this one's children
            # still have to be told where it listens.
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPSManager.PIPE_DIR
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = MPSManager.LOG_DIR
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

            # The pipe and log directories are how a client finds the server,
            # so they belong in this process's environment and are inherited by
            # every worker.
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = MPSManager.PIPE_DIR
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = MPSManager.LOG_DIR

            # CUDA_VISIBLE_DEVICES goes to the daemon and stops there. Setting
            # it on this process was invisible for --gpu 0, where the remap is
            # the identity, and broke every other value: the workers inherited
            # a view holding one device at index 0 and then asked for
            # cuda:gpu_index, which is an invalid ordinal — K workers dying
            # before they train. Everything else in this codebase addresses the
            # card by its real index (NVML ignores the variable anyway), so the
            # variable is scoped to the one process that needs it.
            subprocess.run(
                ["nvidia-cuda-mps-control", "-d"],
                check=True,
                capture_output=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_index)},
            )
            # It returns once the daemon is in the background.
            MPSManager._sign()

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
            # Again: by now it has the pid it keeps.
            MPSManager._sign()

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
            MPSManager._unsign()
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
                MPSManager._unsign()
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
        if MPSManager.is_running():
            return False
        MPSManager._unsign()
        return True


def gpu_state(gpu_index: int) -> str | None:
    """This strategy's ``prepare``: the GPU's compute mode before the
    campaign, which :func:`release_gpu` puts back."""
    return gpu_compute_mode(gpu_index)


def release_gpu(gpu_index: int, mode_before: str | None) -> None:
    """This strategy's teardown (``MPS.teardown`` in the catalog): what a
    killed cell leaves behind — an orphaned daemon, and the GPU in
    EXCLUSIVE_PROCESS when it was DEFAULT before the campaign. A no-op when
    neither is there."""
    if MPSManager.is_running() and MPSManager.orphaned():
        MPSManager.stop()
    if mode_before == "DEFAULT" and gpu_compute_mode(gpu_index) == "EXCLUSIVE_PROCESS":
        ok, why = MPSManager.set_compute_mode(gpu_index, mode_before)
        if not ok:
            print(
                f"  [WARN] GPU {gpu_index} is still in EXCLUSIVE_PROCESS ({why}). "
                f"Run: nvidia-smi -i {gpu_index} -c {mode_before}",
                file=sys.stderr,
            )
