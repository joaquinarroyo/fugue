"""CLI for running benchmark experiments."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import warnings
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Pin the TorchInductor cache dir BEFORE torch is imported (helpers.registries
# pulls in torch, and inductor resolves/memoizes its cache dir at import time).
# ExperimentRunner.run wipes this dir before each compiled run so torch.compile
# warmup is measured cold and repeated runs stay comparable.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/fugue_inductor")

from fugue.core.executors import (
    baseline_slug,
    executor_slugs,
    feature_specs,
    get_executor,
    scheduler_choices,
    sweep_names,
)
from fugue.core.workloads import build_workload, workload_class, workload_slugs
from fugue.helpers import paths
from fugue.helpers.registries import Registries
from fugue.helpers.tasks import task_slugs

if TYPE_CHECKING:
    from fugue.core.executors import ExecutionStrategy
    from fugue.core.workloads import WorkloadStrategy

# ── Suppress noisy warnings ──────────────────────────────────────────
# NumPy 2.4: torchvision CIFAR pickle loader calls dtype(align=0) instead of align=False
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*align.*")
# Ray 2.53: internal FutureWarnings about API changes (tune, air, accelerators)
warnings.filterwarnings("ignore", category=FutureWarning, module="ray")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ray")
# pynvml: deprecation notice when nvidia-ml-py imports legacy bindings
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=r".*pynvml.*deprecated.*"
)
# pandas 2.3: concat with empty/all-NA DataFrames in ArtifactManager CSV append
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*DataFrame concatenation with empty or all-NA entries is deprecated.*",
)
# Reduce Ray log verbosity to errors only (skip scheduler/resource chatter)
logging.getLogger("ray").setLevel(logging.ERROR)
logging.getLogger("ray.tune").setLevel(logging.ERROR)


class ExperimentRunner:
    """
    Context class for running experiments using Strategy pattern.

    This class coordinates workload generation and execution strategies,
    following the Strategy pattern where:
    - Context: ExperimentRunner
    - Strategies: WorkloadStrategy and ExecutionStrategy
    """

    def __init__(self):
        """Initialize the experiment runner with no strategies set."""
        self._workload_strategy: WorkloadStrategy | None = None
        self._executor_strategy: ExecutionStrategy | None = None
        self._exp_config: dict[str, Any] = dict()
        self._exp_id: str | None = None
        self._mode: str | None = None
        self._runs: dict[str, dict[str, Any]] = Registries.RUNS

    def set_workload_strategy(self, strategy: WorkloadStrategy):
        """
        Set the workload generation strategy.

        Args:
            strategy: Instance of WorkloadStrategy (EnsembleWorkload, CVWorkload, HPOWorkload)
        """
        self._workload_strategy = strategy

    def set_executor_strategy(self, strategy: ExecutionStrategy):
        """
        Set the execution strategy.

        Args:
            strategy: Instance of ExecutionStrategy (SequentialExecutor, MPSExecutor, etc.)
        """
        self._executor_strategy = strategy

    def configure_experiment(self, exp_id: str):
        """
        Configure the experiment by loading its configuration.

        Args:
            exp_id: Experiment ID (e.g., "E01")

        Raises:
            KeyError: If experiment ID not found in registry
        """
        self._exp_id = exp_id
        self._exp_config = Registries.RUNS[exp_id]
        self._mode = self._exp_config.get("type", None)

    def generate_jobs(self, **kwargs) -> list:
        """
        Generate jobs using the configured workload strategy.

        Args:
            **kwargs: Strategy-specific parameters

        Returns:
            List of JobSpec instances

        Raises:
            RuntimeError: If workload strategy or experiment not configured
        """
        if self._workload_strategy is None:
            raise RuntimeError(
                "Workload strategy not set. Call set_workload_strategy() first."
            )
        if self._exp_id is None:
            raise RuntimeError(
                "Experiment not configured. Call configure_experiment() first."
            )

        return self._workload_strategy.generate_jobs(self._exp_id, **kwargs)

    def execute_jobs(
        self,
        jobs: list,
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs using the configured execution strategy.

        Args:
            jobs: List of JobSpec instances
            gpu_index: CUDA device index
            seed: Random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)

        Raises:
            RuntimeError: If executor strategy not configured
        """
        if self._executor_strategy is None:
            raise RuntimeError(
                "Executor strategy not set. Call set_executor_strategy() first."
            )

        return self._executor_strategy.execute(
            jobs=jobs,
            gpu_index=gpu_index,
            seed=seed,
        )

    def save_metrics(
        self,
        results: list[dict[str, Any]],
        group_metrics: dict[str, Any],
        exp_id: str,
        executor_name: str,
        save_results: bool = True,
    ) -> tuple[str, Path]:
        """
        Save experiment metrics and artifacts to disk.

        Args:
            results: List of individual job results
            group_metrics: Aggregated group-level metrics
            exp_id: Experiment ID
            executor_name: Name of the executor used
            save_results: Whether to save results to disk

        Returns:
            Tuple of (group_id, group_dir)
        """
        from fugue.helpers.artifacts import ArtifactManager

        # Add metadata to group_metrics
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        group_metrics["exp_id"] = exp_id
        group_metrics["mode"] = self._mode
        group_metrics["size"] = self._exp_config.get("size")
        group_metrics["timestamp"] = timestamp
        group_id = group_metrics["group_id"]

        # Results are rows in the master CSVs; there is no per-run directory
        # tree any more. See ArtifactManager for why it went away.
        runs_dir = paths.runs_dir()

        for result in results:
            if "error" in result:
                print(f"  [ERROR] {result.get('job_id')}: {result.get('error')}")
                continue

            if save_results:
                ArtifactManager.append_individual(
                    result,
                    group_id=group_id,
                    executor=executor_name,
                    num_workers=group_metrics.get("num_workers"),
                )
                print(f"  Saved: {result.get('job_id', 'unknown')}")

        # Print summary. Energy comes from NVML and is None on a host without
        # it — a run that finished should not die in its own summary line.
        energy = group_metrics.get("energy_group")
        print(f"\n{'=' * 50}")
        print(f"T_group: {group_metrics['T_group']:.2f}s")
        print(f"Throughput: {group_metrics['throughput_group']:.1f} samples/s")
        print(f"Energy: {energy:.1f} J" if energy is not None else "Energy: n/a")

        # Save group-level metrics and master CSVs
        if save_results:
            ArtifactManager.append_group(group_metrics, results)
            print(f"Group: {group_id}")
            print(
                f"Master CSVs: {runs_dir / 'master_individual.csv'}, "
                f"{runs_dir / 'master_groups.csv'}"
            )

        return group_id, runs_dir

    def run(
        self,
        exp_id: str,
        executor_name: str,
        gpu_index: int = 0,
        seed: int = 42,
        split_seed: int = 0,
        save_results: bool = True,
        compile: bool = False,
        scheduler: str = "fifo",
        features=None,
        max_parallel: int | None = None,
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Run a complete experiment: configure, generate jobs, and execute.

        Args:
            exp_id: Experiment ID (e.g., "E01")
            executor_name: Name of executor ("seq", "mp", "ray", "unified_model")
            gpu_index: CUDA device index
            seed: Random seed for reproducibility
            split_seed: Seed for data splitting
            save_results: Whether to save results to disk
            scheduler: Ray Tune trial scheduler for HPO+ray runs (fifo, asha, median, hyperband)
            features: The executor's own feature object, when it declares one
            max_parallel: Cap on concurrent units, overriding the estimate
            num_workers: DataLoader workers per unit, overriding the estimate

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        from fugue.core.executors import build_executor

        # Configure experiment
        self.configure_experiment(exp_id)

        # Both strategies come from their registry: which workload types and
        # which executors exist is not knowledge this function should carry.
        self.set_workload_strategy(build_workload(self._mode))
        self.set_executor_strategy(
            build_executor(
                executor_name,
                scheduler=scheduler,
                features=features,
                max_parallel=max_parallel,
                num_workers=num_workers,
            )
        )

        # Cold TorchInductor cache per invocation. Each benchmark run measures
        # torch.compile warmup from scratch, so repeated runs are comparable and
        # no experiment reuses another's compiled kernels (a warm cross-run cache
        # silently understated compile times, especially for short runs). Pin the
        # cache dir explicitly — executors os.environ.setdefault to it and Ray
        # actors inherit it — then wipe it before any compilation. The cache
        # still warms WITHIN a run (shared across the group's jobs / actors);
        # only cross-invocation reuse is eliminated.
        cache_dir = os.environ.setdefault(
            "TORCHINDUCTOR_CACHE_DIR", "/tmp/fugue_inductor"
        )
        if compile:
            shutil.rmtree(cache_dir, ignore_errors=True)

        # Generate jobs
        jobs = self.generate_jobs(split_seed=split_seed, compile=compile)

        print(
            f"\n[Benchmark] Running {exp_id} ({self._mode}) with {len(jobs)} jobs using '{executor_name}' executor\n"
        )

        # Execute jobs
        results, group_metrics = self.execute_jobs(
            jobs=jobs,
            gpu_index=gpu_index,
            seed=seed,
        )

        # Save metrics and artifacts
        self.save_metrics(
            results=results,
            group_metrics=group_metrics,
            exp_id=exp_id,
            executor_name=executor_name,
            save_results=save_results,
        )

        return results, group_metrics

    @staticmethod
    def list_experiments():
        """Display available experiments from the registry."""
        print("\nAvailable experiments:")
        for k, v in Registries.RUNS.items():
            if v.get("type") == "multi_model":
                entries = v.get("models", [])
                summary = ", ".join(
                    f"{e.get('name', '?')}/{e.get('dataset', '?')}" for e in entries
                )
                print(f"\n{k}: [{summary}] (multi_model)")
            else:
                # A plugin workload need not carry a single model or dataset.
                # Listing is for reading, so an absent field prints as absent
                # instead of ending the listing at that experiment.
                print(
                    f"\n{k}: {v.get('dataset', '?')} + {v.get('model', '?')} "
                    f"({v.get('type', '?')})"
                )
                # A sweep declares its hyperparameters in the search space and
                # may carry none at the top level. Indexing them directly meant
                # `fugue list` died on the first HPO experiment and printed
                # nothing about the ones after it.
                space = v.get("search_space") or {}
                fields = []
                for key in ("batch_size", "epochs", "lr"):
                    if v.get(key) is not None:
                        fields.append(f"{key}={v[key]}")
                    elif key in space:
                        swept = "|".join(str(x) for x in space[key])
                        fields.append(f"{key}={swept}")
                print(f"   {', '.join(fields) if fields else 'no hyperparameters'}")

    @staticmethod
    def validate_experiments() -> int:
        """Check every experiment resolves. Returns a process exit code.

        WHY THIS EXISTS.  A typo in ``experiments.json`` — a misspelled model,
        a dataset that was never registered, a missing ``epochs`` — used to
        surface halfway through job generation, i.e. after the GPU had already
        been reserved and, on the multi-hour campaigns, after other experiments
        had run. This walks the whole registry up front and reports every
        problem at once.

        It trains nothing and loads no dataset, but it is not GPU-free: it
        reads the profile bucket for the active card, which queries NVML for
        the device name. That is a device *identification*, not an allocation,
        so it is safe to run alongside a campaign — but it does initialise
        NVML, which is worth knowing before running it on a busy host.

        Checks per experiment: required keys, known workload type, model and
        dataset registered (plugins included), and a RAM/VRAM profile present
        for each (model, dataset) pair on this machine's GPU.
        """
        models = set(Registries.available_models())
        datasets = set(Registries.available_datasets())

        # Profiles are per-GPU, and a card nobody profiled simply has none.
        profiles = Registries.PROFILES

        errors: list[str] = []
        warnings_: list[str] = []

        for exp_id, cfg in Registries.RUNS.items():
            try:
                workload = workload_class(cfg.get("type"))
            except ValueError as exc:
                errors.append(f"{exp_id}: {exc}")
                continue

            # What a definition must contain is the workload's business, and
            # each one answers for its own shape.
            errors += workload.validate(exp_id, cfg)

            for model, dataset in workload.model_dataset_pairs(cfg):
                if not model or not dataset:
                    continue
                if model.lower() not in models:
                    errors.append(f"{exp_id}: model {model!r} is not registered")
                if dataset.lower() not in datasets:
                    errors.append(f"{exp_id}: dataset {dataset!r} is not registered")
                key = f"{model.lower()}__{dataset.lower()}"
                if key not in profiles:
                    warnings_.append(
                        f"{exp_id}: no RAM/VRAM profile for {key!r} — it will "
                        f"run with every job at once unless you pass "
                        f"--max-parallel. Measure it with "
                        f"`fugue profile --filter {key}`"
                    )

        total = len(Registries.RUNS)
        print(f"\nValidating {total} experiments ...")
        print(f"  models registered   : {len(models)}")
        print(f"  datasets registered : {len(datasets)}")
        # On a host with no CUDA the GPU key is a fallback to the first bucket,
        # so profile warnings below say more about this machine than about the
        # registry. Make that explicit.
        from fugue.helpers.hardware import HardwareInfo

        try:
            HardwareInfo.get_gpu_key()
            origin = ""
        except Exception:
            origin = " (no CUDA here — fallback bucket; check on the GPU host)"
        print(f"  profiles for {Registries.GPU_KEY}: {len(profiles)}{origin}")

        for w in warnings_:
            print(f"  ⚠️  {w}")
        for e in errors:
            print(f"  ❌ {e}")

        if errors:
            print(f"\n{len(errors)} error(s), {len(warnings_)} warning(s).")
            return 1
        if warnings_:
            print(
                f"\nOK with {len(warnings_)} warning(s) — those experiments run "
                f"unestimated: every job at once, or whatever --max-parallel says."
            )
            return 0
        print("\n✅ All experiments resolve.")
        return 0


def _positive_int(raw: str) -> int:
    """A count that has to be at least one — 0 and -1 are silent disasters."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {raw!r}")
    return value


def _non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected 0 or more, got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Extracted so tests can introspect the parser contract without spawning a
    subprocess or running an actual experiment.
    """
    p = argparse.ArgumentParser(prog="fugue run", description="Run one experiment")
    p.add_argument(
        "--exp",
        nargs="+",
        metavar="SELECTION",
        help="Experiments: ids (E01 E03), a comma list (1,4,5), an inclusive range (E08:E10, E08:), or all",
    )
    p.add_argument(
        "--exec",
        dest="executor",
        nargs="+",
        default=[baseline_slug()],
        choices=executor_slugs(),
        help=f"Execution strategies to run (default: {baseline_slug()})",
    )
    # Describing a run instead of naming one. Everything downstream reads the
    # experiment out of the registry, so these flags build a definition and put
    # it there for this process — no edit to experiments.json, no file to keep.
    adhoc = p.add_argument_group(
        "ad-hoc experiment",
        "Describe a run instead of picking one with --exp",
    )
    adhoc.add_argument("--model", nargs="+", metavar="NAME", help="Model(s) to train")
    adhoc.add_argument("--dataset", nargs="+", metavar="NAME", help="Dataset(s)")
    adhoc.add_argument(
        "--type",
        dest="workload",
        choices=workload_slugs(),
        default="ensemble",
        help="Workload type for the ad-hoc experiment (default: ensemble)",
    )
    adhoc.add_argument(
        "--k",
        type=int,
        default=3,
        metavar="N",
        help="Committee members / CV folds (HPO takes its count from the search space)",
    )
    adhoc.add_argument(
        "--task",
        choices=task_slugs(),
        default="classification",
        help="What the model learns: decides the loss and what 'accuracy' means",
    )
    adhoc.add_argument("--epochs", type=int, default=5, metavar="N")
    adhoc.add_argument("--batch-size", type=int, default=128, metavar="N")
    adhoc.add_argument("--lr", type=float, default=0.01, metavar="F")
    adhoc.add_argument("--optimizer", default="adamw", metavar="NAME")
    adhoc.add_argument(
        "--search-space",
        nargs="+",
        default=None,
        metavar="KEY=V1,V2",
        help="HPO grid, e.g. --search-space lr=0.1,0.01 batch_size=64,128",
    )
    adhoc.add_argument(
        "--name",
        default="adhoc",
        metavar="ID",
        help="Experiment id recorded for the ad-hoc run (default: adhoc)",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    p.add_argument("--gpu", type=int, default=0, help="GPU ID to use (default: 0)")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Reproducible kernels instead of cudnn benchmark mode. Costs "
            "throughput, so it is off for wall-clock measurements; turn it on "
            "when what is being compared across strategies is the model's "
            "output rather than its speed. Either way the mode is recorded in "
            "the results"
        ),
    )
    p.add_argument("--split-seed", type=int, default=0, help="Seed for data splitting")
    # Manual layout. Without a RAM/VRAM profile the estimator has nothing to
    # divide by and runs everything at once; these two are how you walk the
    # group size down until it fits, instead of profiling first.
    p.add_argument(
        "--max-parallel",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Cap concurrent jobs (sub-models for unified_model). Default: estimated from the profile, or all at once when there is none",
    )
    p.add_argument(
        "--num-workers",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help="DataLoader workers per job. Default: estimated",
    )
    p.add_argument(
        "--no-save-results", action="store_true", help="Whether to save results to disk"
    )
    p.add_argument(
        "--compile",
        nargs="?",
        const="on",
        default="off",
        choices=["off", "on", "both"],
        help="torch.compile: off (default), on, or both — 'both' runs each cell twice",
    )
    p.add_argument(
        "--scheduler",
        nargs="+",
        default=None,
        choices=list(scheduler_choices()),
        help="Trial schedulers, for executors that take one (default: fifo)",
    )
    # Matrix controls. Everything above selects cells; these say how to run them.
    p.add_argument(
        "--passes",
        type=_positive_int,
        default=1,
        metavar="N",
        help="Repeat the whole matrix N times (default: 1)",
    )
    p.add_argument(
        "--retries",
        type=_positive_int,
        default=1,
        metavar="N",
        help="Attempts per cell before giving up on it (default: 1)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells already recorded in master_groups.csv (per pass)",
    )
    p.add_argument(
        "--since",
        type=str,
        default="",
        metavar="TIMESTAMP",
        help="With --resume, only rows at or after this timestamp count as done (e.g. 20260812_120000)",
    )
    sweeps = sweep_names()
    p.add_argument(
        "--sweep",
        choices=sweeps,
        default="",
        help=(
            "Walk an executor's named ladder of feature settings, one run per "
            f"rung, instead of a single run. Declared by the executors: {', '.join(sweeps)}"
            if sweeps
            else argparse.SUPPRESS
        ),
    )

    # An executor's own flags, declared by the executor. Anything about the
    # unified model's extensions used to be written out here, in a parser that
    # every executor shares.
    for spec in feature_specs():
        fs = spec.features()
        if fs is None:
            continue
        group = p.add_argument_group(f"{spec.label} ({spec.slug}) options")
        fs.add_arguments(group)
    return p


def define_adhoc_experiment(args) -> str:
    """Turn the ad-hoc flags into a registry entry and return its id.

    The definition is exactly the shape ``experiments.json`` uses, so from here
    on an ad-hoc run is indistinguishable from a registered one: same workloads,
    same executors, same columns in the results.
    """
    models = args.model or []
    datasets = args.dataset or []
    if not models or not datasets:
        raise SystemExit("fugue run: an ad-hoc experiment needs --model and --dataset")

    common: dict[str, Any] = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "optimizer": args.optimizer,
        "task": args.task,
    }
    # What else the config needs is the workload's business — it is the same
    # thing its ``required_keys`` declares. Deciding it here with an if-chain
    # over the built-in slugs meant ``--type`` accepted a registered fifth
    # workload and then handed it a config missing its own keys.
    workload = workload_class(args.workload)
    if not workload.pairs_models_with_datasets and (
        len(models) > 1 or len(datasets) > 1
    ):
        raise SystemExit(
            f"fugue run: --type {args.workload} takes one --model and one "
            f"--dataset (several are only for a workload that pairs them)"
        )
    if not workload.pairs_models_with_datasets:
        common = {"model": models[0], "dataset": datasets[0], **common}
    cfg: dict[str, Any] = {"type": args.workload, **workload.adhoc_config(common, args)}

    try:
        Registries.define_experiment(args.name, cfg)
    except ValueError as exc:  # a name the registry already uses
        raise SystemExit(f"fugue run: {exc}") from exc
    print(f"  [adhoc] {args.name}: {cfg}")
    return args.name


def _adhoc_argv(args) -> list[str]:
    """The ad-hoc flags, so a child process rebuilds the same definition."""
    argv = ["--name", args.name, "--type", args.workload, "--task", args.task]
    argv += ["--model", *args.model, "--dataset", *args.dataset]
    argv += ["--epochs", str(args.epochs), "--batch-size", str(args.batch_size)]
    argv += ["--lr", str(args.lr), "--optimizer", args.optimizer, "--k", str(args.k)]
    if args.search_space:
        argv += ["--search-space", *args.search_space]
    return argv


def _features_for(executor: str, args):
    """The feature object ``executor`` should be built with, or None.

    Every executor answers for its own flags: which exist, what each defaults
    to, and how a baseline switch overrides them. This function only knows
    that some executors have such a thing.
    """
    fs = get_executor(executor).features()
    return fs.build(fs.values(args)) if fs is not None else None


def _feature_argv(args) -> list[str]:
    """Executor feature flags as typed, so a child cell runs what was asked."""
    argv: list[str] = []
    for spec in feature_specs():
        fs = spec.features()
        if fs is not None:
            argv += fs.argv_as_passed(args)
    return argv


def run(argv: Sequence[str] | None = None) -> int:
    """Run one experiment, or a whole matrix of them — ``fugue run``.

    One cell runs here, in this process. More than one — several experiments,
    executors, compile modes, ablation configs, or repeated passes — goes to
    ``core.campaign``, which spawns a fresh process per cell for the same
    reason the shell scripts did: every measurement in this project assumes a
    cold TorchInductor cache and a clean CUDA context.
    """
    from fugue.core import campaign

    args = build_parser().parse_args(argv)

    # --exp names experiments the registry already has; --model/--dataset
    # describe one it does not. A child process spawned for a matrix cell gets
    # both, because the cell carries the id and the shared flags carry the
    # definition it has to rebuild.
    adhoc = bool(args.model or args.dataset)
    if adhoc:
        if args.exp and args.exp != [args.name]:
            raise SystemExit(
                f"fugue run: --exp {' '.join(args.exp)} names registered experiments "
                f"and --model/--dataset describe a new one; pick one or the other"
            )
        args.exp = [define_adhoc_experiment(args)]
    elif not args.exp:
        raise SystemExit(
            "fugue run: pass --exp (see `fugue list`) or describe a run with "
            "--model and --dataset"
        )

    if args.since and not args.resume:
        raise SystemExit("fugue run: --since only means something with --resume")

    cells = campaign.expand(args)
    if not cells:
        raise SystemExit(
            f"fugue run: --exp {' '.join(args.exp)} selected no experiments "
            f"(a range runs low to high, e.g. E02:E05)"
        )

    # A matrix whenever there is more than one cell, or anything the in-process
    # path cannot provide: repeated passes, resume, and retries/watchdog — all
    # three need a child process per cell to be able to kill and re-run one.
    if len(cells) > 1 or args.passes > 1 or args.resume or args.retries > 1:
        shared = ["--seed", str(args.seed), "--gpu", str(args.gpu)]
        if getattr(args, "deterministic", False):
            shared.append("--deterministic")
        shared += ["--split-seed", str(args.split_seed)]
        if adhoc:
            shared += _adhoc_argv(args)
        if args.no_save_results:
            shared.append("--no-save-results")
        if args.max_parallel is not None:
            shared += ["--max-parallel", str(args.max_parallel)]
        if args.num_workers is not None:
            shared += ["--num-workers", str(args.num_workers)]
        # Feature flags travel too, except when a sweep is walking them:
        # there each cell carries its own. Without this a matrix run of
        # --unified-model-baseline silently ran with every extension ON.
        if not args.sweep:
            shared += _feature_argv(args)
        return campaign.run_matrix(
            campaign.Matrix(
                cells=cells,
                passes=args.passes,
                retries=args.retries,
                resume=args.resume,
                since=args.since,
                shared=shared,
            )
        )

    cell = cells[0]
    # Once, here, before anything builds a model: the backend mode is a
    # property of the process, and `Utils.set_seed` runs per job inside the
    # executors where nothing knows what the run was asked for.
    from fugue.helpers.utils import Utils

    Utils.set_determinism(bool(getattr(args, "deterministic", False)))
    features = _features_for(cell.executor, args)
    if features is not None:
        # The signature comes from the declaration, not from the built object:
        # an executor declaring features does not owe the format a method.
        declared = get_executor(cell.executor).features()
        assert declared is not None
        print(f"  [{cell.executor}/features] {declared.csv_str(features)}")

    # Create runner and execute experiment
    runner = ExperimentRunner()
    runner.run(
        exp_id=cell.exp,
        executor_name=cell.executor,
        gpu_index=args.gpu,
        seed=args.seed,
        split_seed=args.split_seed,
        save_results=not args.no_save_results,
        compile=cell.compile,
        scheduler=cell.scheduler,
        features=features,
        max_parallel=args.max_parallel,
        num_workers=args.num_workers,
    )
    return 0
