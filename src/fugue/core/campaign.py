"""Running a matrix of experiments from one ``fugue run``.

This is what the six ``scripts/run_*.sh`` used to be: a loop over experiments,
executors, compile modes and ablation configs, with resume, retries and a
watchdog. They were bash because the CLI took one experiment at a time.

WHY A SUBPROCESS PER CELL. Every measurement in this project was taken by a
fresh process, and several of the numbers only mean anything under that
assumption: a compiled run wipes its TorchInductor cache before training so
compile warmup is measured cold, the CUDA context starts clean, and the allocator has
no fragmentation left over from the previous experiment. Looping in-process
would quietly change all three. It is also what makes the watchdog possible:
a hung cell can be killed and retried, which is not something a thread stuck
in a DataLoader lock allows.
"""

from __future__ import annotations

import contextlib
import csv
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from fugue.core.executors import default_scheduler, get_executor
from fugue.core.parser import DEFAULT_SEED, DEFAULT_SPLIT_SEED
from fugue.helpers import paths
from fugue.helpers.compiling import DEFAULT_COMPILE_MODE, recorded_compile_mode
from fugue.helpers.experiments import config_id

_EXP_ID = re.compile(r"^E?(\d+)$")


def parse_selection(tokens: list[str], known: list[str]) -> list[str]:
    """Resolve experiment selectors against the registry, preserving its order.

    Accepts ids (``E01``), bare numbers (``1``), inclusive ranges (``E08:E10``,
    ``8:``) and ``all``. Ranges are resolved against the registry rather than by
    formatting numbers, so a registry that skips an id does not produce one that
    does not exist.
    """
    if not tokens or tokens == ["all"]:
        return list(known)

    index = {e: i for i, e in enumerate(known)}

    def _resolve(token: str) -> str:
        raw = token.strip()
        # An id the registry has, spelled exactly: ids are not required to look
        # like E07 — a plugin registry, or an ad-hoc run named on the command
        # line, can call them whatever it likes.
        for candidate in (raw, raw.upper()):
            if candidate in index:
                return candidate
        m = _EXP_ID.match(raw.upper())
        if not m:
            raise SystemExit(f"fugue run: cannot read experiment {token!r}")
        exp = f"E{int(m.group(1)):02d}"
        if exp not in index:
            raise SystemExit(f"fugue run: unknown experiment {exp} (see `fugue list`)")
        return exp

    selected: list[str] = []
    for token in tokens:
        for part in token.split(","):
            if not part:
                continue
            if ":" in part:
                lo, _, hi = part.partition(":")
                start = index[_resolve(lo)] if lo else 0
                stop = index[_resolve(hi)] if hi else len(known) - 1
                selected += known[start : stop + 1]
            else:
                selected.append(_resolve(part))

    seen: set[str] = set()
    unique: list[str] = []
    for exp in selected:
        if exp not in seen:
            seen.add(exp)
            unique.append(exp)
    return unique


@dataclass(frozen=True)
class Cell:
    """One run: an experiment under one executor, in one configuration."""

    exp: str
    executor: str
    compile: bool
    #: Empty for an executor that does not schedule. Resolved from the
    #: executor at expansion, never defaulted to one scheduler's name.
    scheduler: str = ""
    features: tuple[str, ...] | None = None  # the features a sweep rung turns on
    label: str = ""
    #: What this cell will write to ``features``. Empty for executors that
    #: do not record one. Resume compares against it, so it has to be what the
    #: run *will* record and not what an ablation rung happens to look like:
    #: every unified-model run writes a signature, not just the ablation ones.
    signature: str = ""
    #: The torch.compile mode the run will use when ``compile`` is on.
    compile_mode: str = DEFAULT_COMPILE_MODE
    #: Whether the run drops the short last training batch.
    drop_last: bool = True

    @property
    def compile_mode_csv(self) -> str:
        """The ``compile_mode`` this cell will write, for resume. Blank when it
        does not compile, and blank in every row from before the column, so a
        compiled cell never counts a run whose mode nobody recorded."""
        return recorded_compile_mode(self.compile, self.compile_mode)

    @property
    def features_csv(self) -> str:
        """The ``features`` signature this cell will write, for resume.

        Asked of the executor rather than assembled here: the tokens and their
        order are its business, and a second copy of them is a copy that can
        disagree with what the run actually records.
        """
        if self.features is None:
            return self.signature
        fs = get_executor(self.executor).features()
        if fs is None:
            return ""
        return fs.signature(fs.values_for(self.features), compiled=self.compile)

    def describe(self) -> str:
        bits = [self.exp, self.executor]
        if self.compile:
            bits.append(f"compile:{self.compile_mode}")
        if self.scheduler and get_executor(self.executor).supports_scheduler:
            bits.append(self.scheduler)
        if self.label:
            bits.append(self.label)
        return "  ".join(bits)

    def argv(self, shared: list[str]) -> list[str]:
        """Command line for the child process running exactly this cell."""
        argv = ["--exp", self.exp, "--exec", self.executor, *shared]
        if self.compile:
            argv.append("--compile")
        if self.scheduler and get_executor(self.executor).supports_scheduler:
            argv += ["--scheduler", self.scheduler]
        fs = get_executor(self.executor).features()
        if self.features is not None and fs is not None:
            argv += fs.argv(fs.values_for(self.features))
        return argv


@dataclass
class Matrix:
    """The cells to run and how to run them."""

    cells: list[Cell]
    passes: int = 1
    retries: int = 1
    resume: bool = False
    since: str = ""
    shared: list[str] = field(default_factory=list)
    watchdog_interval: float = 120.0
    watchdog_strikes: int = 3

    def pinned(self, flag: str) -> str | None:
        """The value ``flag`` carries in the shared flags, if it is there."""
        for name, value in zip(self.shared, self.shared[1:]):
            if name == flag:
                return value
        return None

    @property
    def gpu_index(self) -> int:
        """The card the cells run on, read back out of the flags they carry.

        The watchdog has to watch the same one: it queried device 0 whatever
        `--gpu` said, so on any other card it saw an idle GPU throughout and
        the "hung" verdict rested on the CPU check alone — which fires during
        a torch.compile, the exact case the two-signal rule exists to survive.
        """
        for flag, value in zip(self.shared, self.shared[1:]):
            if flag == "--gpu":
                with contextlib.suppress(ValueError):
                    return int(value)
        return 0


def expand(args) -> list[Cell]:
    """Cartesian product of the selectors, in registry order.

    Each cell of an executor with features carries the signature that run will
    record, so ``--resume`` compares a cell against what it is actually going
    to write rather than against a rung it never asked for.

    ``--sweep`` expands only for the executor that declares that sweep: an
    executor with no such ladder runs its ordinary compile modes instead of
    silently repeating one configuration under six labels.
    """
    from fugue.helpers.registries import Registries

    exps = parse_selection(args.exp, list(Registries.RUNS))
    compile_modes = {"off": [False], "on": [True], "both": [False, True]}[args.compile]
    compile_mode = getattr(args, "compile_mode", DEFAULT_COMPILE_MODE)
    drop_last = not getattr(args, "keep_last_batch", False)

    cells: list[Cell] = []
    for exp in exps:
        for executor in args.executor:
            # Schedulers only mean something for an executor that schedules,
            # and a sweep only for the executor that declares it: expanding
            # either elsewhere produces duplicate runs of one configuration.
            spec = get_executor(executor)
            schedulers = (
                args.scheduler or [default_scheduler(executor)]
                if spec.supports_scheduler and _schedules_trials(exp)
                else [""]
            )
            fs = spec.features()
            sweep = fs.sweep(args.sweep) if (fs and args.sweep) else None

            # Per compile mode: a compiled run records its features as the
            # executor normalises them for compiling (streams off).
            signatures = {
                c: fs.signature(fs.values(args), c) if fs is not None else ""
                for c in (False, True)
            }
            for scheduler in schedulers:
                if sweep is not None:
                    for rung in sweep.rungs:
                        cells.append(
                            Cell(
                                exp,
                                executor,
                                rung.compile,
                                scheduler,
                                rung.enabled,
                                rung.label,
                                compile_mode=compile_mode,
                                drop_last=drop_last,
                            )
                        )
                    continue
                for compiled in compile_modes:
                    cells.append(
                        Cell(
                            exp,
                            executor,
                            compiled,
                            scheduler,
                            signature=signatures[compiled],
                            compile_mode=compile_mode,
                            drop_last=drop_last,
                        )
                    )
    return cells


def _schedules_trials(exp: str) -> bool:
    """Whether this experiment's jobs are trials a scheduler can act on.

    Ray records a scheduler only for those, so a Ray cell of any other
    experiment carried "fifo" against rows that say nothing: resume never
    counted them and each ``--passes N`` re-ran all N passes, and
    ``--scheduler fifo asha`` ran one configuration twice under two labels.
    """
    from fugue.core.workloads import workload_class
    from fugue.helpers.registries import Registries

    try:
        return workload_class(Registries.RUNS[exp].get("type")).uses_trial_scheduler
    except (KeyError, ValueError):
        return False


def _same_number(recorded: str | None, wanted: str | None) -> bool:
    """CSV numbers come back as "8" or "8.0": compare them as numbers."""
    if wanted is None:
        return True
    try:
        return float(recorded or "nan") == float(wanted)
    except ValueError:
        return False


def _same_seed(recorded: str | None, wanted: str | None, default: int) -> bool:
    """Whether a row ran with this seed. Blank is a row from before the column,
    which counts only for a run that did not ask for another seed."""
    return _same_number(recorded or str(default), wanted)


def done_count(
    cell: Cell,
    since: str,
    groups_csv: Path | None = None,
    *,
    gpu_name: str | None = None,
    num_workers: str | None = None,
    seed: str | None = None,
    split_seed: str | None = None,
    config: str | None = None,
) -> int:
    """How many runs of this cell are already recorded.

    Parsed with :mod:`csv`, not by splitting on commas: ``features`` is a
    quoted field that contains commas (``"vf:1,s:0,fl:0"``), so an awk-style
    split shifts every column after it and the comparison silently never
    matches. That bug made resume a no-op for a whole campaign, and it failed
    in the direction nobody notices — running too much, never too little.
    """
    path = groups_csv or (paths.runs_dir() / "master_groups.csv")
    # Both are the same for every row, and the signature is not free: it
    # resolves the executor's declaration and rebuilds the string.
    expected = cell.features_csv
    scheduled = get_executor(cell.executor).supports_scheduler
    n = 0
    try:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if (
                    row["exp_id"] == cell.exp
                    and row["executor"] == cell.executor
                    and row["compile"] == str(cell.compile)
                    and row.get("compile_mode", "") == cell.compile_mode_csv
                    # Blank in rows from before the column, which ran under
                    # another rule: never counted as this cell.
                    and row.get("drop_last", "") == str(cell.drop_last)
                    and row.get("timestamp", "") >= since
                    and row.get("features", "") == expected
                    and (not scheduled or row.get("scheduler") == cell.scheduler)
                    # A row from another card, or with other workers pinned, is
                    # not this cell having run: it used to count as done.
                    # (--max-parallel is not compared: seq records none and
                    # the unified model records the chunk it ran, not the flag.)
                    and (gpu_name is None or row.get("gpu_name") == gpu_name)
                    and _same_number(row.get("num_workers"), num_workers)
                    and _same_seed(row.get("seed"), seed, DEFAULT_SEED)
                    and _same_seed(
                        row.get("split_seed"), split_seed, DEFAULT_SPLIT_SEED
                    )
                    # The definition behind the id, ad-hoc flags included.
                    # Blank in rows from before the column: the id is all they
                    # have, and all that was ever compared.
                    and (config is None or row.get("config_id") in (None, "", config))
                ):
                    n += 1
    except (FileNotFoundError, KeyError):
        pass
    return n


def _current_gpu_name(gpu_index: int) -> str | None:
    """The card resume compares rows against; None when it cannot be read.

    Read from nvidia-smi rather than torch: this is the long-lived campaign
    driver, and it should not initialise CUDA (nor hold a context on a card
    the MPS daemon runs in exclusive-process mode) to learn a name. It is the
    same NVML string the rows record.
    """
    import subprocess

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def _gpu_is_idle(gpu_index: int = 0) -> bool:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.splitlines()
        return bool(out) and int(out[0].strip()) == 0
    except Exception:
        # No NVML, no verdict: never call a cell hung on missing evidence.
        return False


def _cpu_time(pid: int) -> str | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "time=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return out or None
    except Exception:
        return None


#: How long a cell gets to clean up after SIGTERM. Stopping the MPS daemon alone
#: may take about 30 s.
_TERMINATE_GRACE_S = 60.0


def _terminate(
    proc: subprocess.Popen,
    gpu_index: int,
    mode_before: str | None,
    grace: float = _TERMINATE_GRACE_S,
) -> int:
    """Stop a cell and leave the GPU as it was before it.

    SIGTERM first, which a cell turns into a normal exit that stops MPS and
    restores the compute mode (see ``cli._exit_on_sigterm``). A cell hung in C
    code never gets to run the handler, so SIGKILL follows and the cleanup is
    done from here.
    """
    print(
        f"  waiting up to {grace:.0f} s for the cell to clean up (Ctrl-C kills it now)",
        file=sys.stderr,
        flush=True,
    )
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=grace)
    finally:
        # Also after a clean exit: it ends whatever the cell spawned and left.
        # The cell leads its own session, so its pid names the group even once
        # it is gone. And also when a second Ctrl-C cuts the wait short.
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        code = proc.wait()
        _release_gpu(gpu_index, mode_before)
    return code


def _release_gpu(gpu_index: int, mode_before: str | None) -> None:
    """Undo what a killed MPS cell could not: its daemon and the compute mode."""
    from fugue.core.executors.mps import MPSManager
    from fugue.helpers.hardware import gpu_compute_mode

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


def _wait_with_watchdog(
    proc: subprocess.Popen,
    interval: float,
    strikes: int,
    gpu_index: int = 0,
    mode_before: str | None = None,
) -> int:
    """Wait for a cell, killing it if it stops using both the CPU and the GPU.

    Requiring *both* matters: frozen CPU time alone fires while torch.compile
    is compiling, and an idle GPU alone fires during every data-loading phase.
    The failure this catches is real — a unified-model cell once sat 2h18m
    without CPU time because a forked DataLoader worker inherited a held lock
    from the previous bucket's threads.
    """
    previous = None
    quiet = 0
    while True:
        try:
            return proc.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            pass
        current = _cpu_time(proc.pid)
        if current is not None and current == previous and _gpu_is_idle(gpu_index):
            quiet += 1
            if quiet >= strikes:
                print(
                    f"  [WATCHDOG] pid {proc.pid} hung (cpu={current}, gpu idle) — killing",
                    file=sys.stderr,
                )
                return _terminate(proc, gpu_index, mode_before)
        else:
            quiet = 0
        previous = current


def run_matrix(matrix: Matrix) -> int:
    """Run every cell, pass by pass. Returns a process exit code.

    A failing cell does not stop the campaign — on a multi-hour matrix that
    would throw away everything queued behind it — but it is remembered and
    reported at the end, and the exit code reflects it.
    """
    card = _current_gpu_name(matrix.gpu_index) if matrix.resume else None
    if matrix.resume and card is None:
        # Without the name every card's rows would count, and cells that never
        # ran on this one would be skipped as done.
        print(
            f"[ERROR] --resume: nvidia-smi does not say which card GPU "
            f"{matrix.gpu_index} is, so rows recorded on another one cannot be "
            f"told apart. Fix nvidia-smi, or run without --resume.",
            file=sys.stderr,
        )
        return 2

    if matrix.resume and not matrix.since and any(c.features for c in matrix.cells):
        # A sweep rung records the same signature a plain run of the same
        # configuration does, so resume cannot tell them apart by looking at a
        # row. The campaign scripts carried a cutoff for exactly this.
        print(
            "  [WARN] --resume without --since: earlier runs that happen to share "
            "a rung's feature signature will count as done. Pass --since "
            "<timestamp> to only count this campaign's rows.",
            file=sys.stderr,
        )

    total = len(matrix.cells) * matrix.passes
    print(
        f"\n{'=' * 70}\n"
        f"{total} run(s): {len(matrix.cells)} cell(s) x {matrix.passes} pass(es)\n"
        f"{'=' * 70}"
    )

    from fugue.helpers.hardware import gpu_compute_mode
    from fugue.helpers.registries import Registries

    mode_before = gpu_compute_mode(matrix.gpu_index)
    failed: list[str] = []
    skipped = 0
    done = 0
    for pass_no in range(1, matrix.passes + 1):
        if matrix.passes > 1:
            print(
                f"\n###################### PASS {pass_no}/{matrix.passes} ###############"
            )
        for cell in matrix.cells:
            done += 1
            if (
                matrix.resume
                and done_count(
                    cell,
                    matrix.since,
                    gpu_name=card,
                    num_workers=matrix.pinned("--num-workers"),
                    seed=matrix.pinned("--seed"),
                    split_seed=matrix.pinned("--split-seed"),
                    config=config_id(Registries.RUNS[cell.exp]),
                )
                >= pass_no
            ):
                skipped += 1
                print(
                    f"\n[{done}/{total}] {cell.describe()} — already recorded, skipping"
                )
                continue

            print(f"\n[{done}/{total}] {cell.describe()}")
            argv = [
                sys.executable,
                "-m",
                "fugue.core.commands",
                "run",
                *cell.argv(matrix.shared),
            ]
            for attempt in range(1, matrix.retries + 1):
                # Own session so the watchdog can kill the cell and everything
                # it spawned; the KeyboardInterrupt handler below is what keeps
                # Ctrl-C from leaving that session running with the GPU held.
                proc = subprocess.Popen(argv, start_new_session=True)
                try:
                    code = _wait_with_watchdog(
                        proc,
                        matrix.watchdog_interval,
                        matrix.watchdog_strikes,
                        matrix.gpu_index,
                        mode_before,
                    )
                except KeyboardInterrupt:
                    print(
                        "\n  interrupted — stopping the running cell", file=sys.stderr
                    )
                    _terminate(proc, matrix.gpu_index, mode_before)
                    raise
                if code == 0:
                    break
                print(
                    f"  attempt {attempt}/{matrix.retries} exited with {code}",
                    file=sys.stderr,
                )
                if attempt < matrix.retries:
                    time.sleep(20)
            else:
                failed.append(cell.describe())

    print(f"\n{'=' * 70}")
    print(f"{done - skipped - len(failed)} ok, {skipped} skipped, {len(failed)} failed")
    for name in failed:
        print(f"  ❌ {name}")
    print(f"Results in {paths.runs_dir() / 'master_groups.csv'}")
    return 1 if failed else 0
