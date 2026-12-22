"""CLI for running benchmark experiments."""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import signal
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Pin the TorchInductor cache dir BEFORE torch is imported (helpers.registries
# pulls in torch, and inductor resolves/memoizes its cache dir at import time).
# ExperimentRunner.run wipes this dir before each compiled run so torch.compile
# warmup is measured cold and repeated runs stay comparable.
from fugue.helpers.runtime_env import inductor_cache_dir, setup_process_env

setup_process_env()

from fugue.core.workloads import build_workload, workload_class
from fugue.helpers import paths
from fugue.helpers.artifacts import RunRecord, refuse_old_results
from fugue.helpers.experiments import config_id, recorded_fields
from fugue.helpers.registries import DATASETS, MODELS, Registries
from fugue.strategies import get_strategy

if TYPE_CHECKING:
    from fugue.core.options import RunOptions
    from fugue.core.workloads import WorkloadStrategy
    from fugue.strategies import Strategy

# ── Suppress noisy warnings ──────────────────────────────────────────
# NumPy 2.4: torchvision CIFAR pickle loader calls dtype(align=0) instead of align=False
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*align.*")
# pynvml: deprecation notice when nvidia-ml-py imports legacy bindings
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=r".*pynvml.*deprecated.*"
)
# pandas 2.3: concat with empty/all-NA DataFrames in RunRecord CSV append
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*DataFrame concatenation with empty or all-NA entries is deprecated.*",
)


class ExperimentRunner:
    """Runs one cell: the workload generates the jobs, the strategy runs
    them, and the rows are written here."""

    def __init__(self):
        """Initialize the experiment runner with no strategies set."""
        self._workload_strategy: WorkloadStrategy | None = None
        self._strategy: Strategy | None = None
        self._exp_config: dict[str, Any] = dict()
        self._exp_id: str | None = None
        self._mode: str | None = None

    def set_workload_strategy(self, strategy: WorkloadStrategy):
        """
        Set the workload generation strategy.

        Args:
            strategy: Instance of WorkloadStrategy (EnsembleWorkload, CVWorkload, HPOWorkload)
        """
        self._workload_strategy = strategy

    def set_strategy(self, strategy: Strategy):
        """Set the strategy the cell runs under."""
        self._strategy = strategy

    def configure_experiment(self, exp_id: str):
        """
        Configure the experiment by loading its configuration.

        Args:
            exp_id: Experiment ID (e.g., "demo-ensemble")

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
        Execute jobs with the configured strategy.

        Args:
            jobs: List of JobSpec instances
            gpu_index: CUDA device index
            seed: Random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)

        Raises:
            RuntimeError: If no strategy is set
        """
        if self._strategy is None:
            raise RuntimeError("Strategy not set. Call set_strategy() first.")

        from fugue.strategies.base import run_group

        return run_group(
            self._strategy,
            jobs,
            gpu_index,
            seed,
            workload=self._workload_strategy,
        )

    def save_metrics(
        self,
        record: RunRecord,
        save_results: bool = True,
    ) -> tuple[str, Path]:
        """Print the run's summary and append its rows to the master CSVs.

        Returns:
            Tuple of (group_id, the directory the CSVs are in)
        """
        group = record.group
        # Results are rows in the master CSVs; there is no per-run directory
        # tree any more. See RunRecord for why it went away.
        runs_dir = paths.runs_dir()
        if save_results:
            record.write_jobs()
            for result in record.jobs:
                print(f"  Saved: {result.get('job_id', 'unknown')}")

        # Print summary. Energy comes from NVML and is None on a host without
        # it — a run that finished should not die in its own summary line.
        energy = group.get("energy_group")
        print(f"\n{'=' * 50}")
        print(f"T_group: {group['T_group']:.2f}s")
        print(f"Throughput: {group['throughput_group']:.1f} samples/s")
        print(f"Energy: {energy:.1f} J" if energy is not None else "Energy: n/a")

        if save_results:
            record.write_group()
            print(f"Group: {record.group_id}")
            print(
                f"Master CSVs: {runs_dir / 'master_individual.csv'}, "
                f"{runs_dir / 'master_groups.csv'}"
            )

        return record.group_id, runs_dir

    def run(self, opts: RunOptions) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Run one cell: configure, generate jobs, and execute.

        Args:
            opts: The cell's options — experiment, strategy, compile and its
                mode, seeds, layout overrides, the strategy's switches.

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        from fugue.strategies import build_strategy

        exp_id, executor_name = opts.exp, opts.executor
        Registries.use_gpu(opts.gpu)

        # Configure experiment
        self.configure_experiment(exp_id)

        # Both strategies come from their registry: which workload types and
        # which executors exist is not knowledge this function should carry.
        self.set_workload_strategy(build_workload(self._mode))
        self.set_strategy(build_strategy(executor_name, opts))

        # Cold TorchInductor cache per invocation. Each benchmark run measures
        # torch.compile warmup from scratch, so repeated runs are comparable and
        # no experiment reuses another's compiled kernels (a warm cross-run cache
        # silently understated compile times, especially for short runs). It is
        # fugue's own directory (see runtime_env), never one the user exported.
        # The cache still warms WITHIN a run (shared across the group's jobs /
        # actors); only cross-invocation reuse is eliminated.
        if opts.compile:
            shutil.rmtree(inductor_cache_dir(), ignore_errors=True)

        # Generate jobs
        jobs = self.generate_jobs(split_seed=opts.split_seed, compile=opts.compile)
        # Set here, once, rather than by each workload: the mode is a property
        # of the run, and a workload that forgot to pass it on would compile in
        # the default mode while the command line said otherwise.
        jobs = [
            dataclasses.replace(
                job, compile_mode=opts.compile_mode, drop_last=opts.drop_last
            )
            for job in jobs
        ]

        print(
            f"\n[Benchmark] Running {exp_id} ({self._mode}) with {len(jobs)} jobs using '{executor_name}' executor\n"
        )

        # Read before training: a malformed `record`, or a results file this
        # run could not append to, must not cost the run.
        fields = recorded_fields(self._exp_config)
        if not opts.no_save_results:
            refuse_old_results()

        # Execute jobs
        results, group_metrics = self.execute_jobs(
            jobs=jobs,
            gpu_index=opts.gpu,
            seed=opts.seed,
        )

        record = RunRecord(
            group_metrics,
            results,
            exp_id=exp_id,
            mode=self._mode,
            record=fields,
            seed=opts.seed,
            split_seed=opts.split_seed,
            config_id=config_id(self._exp_config),
            timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
        self.save_metrics(record, save_results=not opts.no_save_results)
        # The caller reads the group row with the run's context in it.
        group_metrics = record.group_row()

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

        It trains nothing, builds no model and loads no dataset, but it is not
        GPU-free: it reads the profile bucket for the active card, which
        queries NVML for the device name. That is a device *identification*,
        not an allocation, so it is safe to run alongside a campaign — but it
        does initialise NVML, which is worth knowing before running it on a
        busy host.

        Checks per experiment: required keys, known workload type, model and
        dataset registered (plugins included), and a RAM/VRAM profile present
        for each (model, dataset) pair on this machine's GPU. Then, once per
        model and dataset the experiments name, that its factory imports and
        takes the arguments fugue calls it with. That imports torch.
        """
        models = set(Registries.available_models())
        datasets = set(Registries.available_datasets())

        # Profiles are per-GPU, and a card nobody profiled simply has none.
        profiles = Registries.PROFILES

        errors: list[str] = []
        warnings_: list[str] = []
        # Each registered factory, and the experiments that name it.
        used_models: dict[str, list[str]] = {}
        used_datasets: dict[str, list[str]] = {}

        try:
            refuse_old_results()
        except ValueError as exc:
            errors.append(str(exc))

        for exp_id, cfg in Registries.RUNS.items():
            try:
                workload = workload_class(cfg.get("type"))
            except ValueError as exc:
                errors.append(f"{exp_id}: {exc}")
                continue

            # What a definition must contain is the workload's business, and
            # each one answers for its own shape.
            errors += workload.validate(exp_id, cfg)
            try:
                recorded_fields(cfg)
            except ValueError as exc:
                errors.append(f"{exp_id}: {exc}")

            for model, dataset in workload.model_dataset_pairs(cfg):
                if not model or not dataset:
                    continue
                if model.lower() not in models:
                    errors.append(f"{exp_id}: model {model!r} is not registered")
                else:
                    used_models.setdefault(model.lower(), []).append(exp_id)
                if dataset.lower() not in datasets:
                    errors.append(f"{exp_id}: dataset {dataset!r} is not registered")
                else:
                    used_datasets.setdefault(dataset.lower(), []).append(exp_id)
                key = Registries.pair_key(model, dataset)
                if key not in profiles:
                    warnings_.append(
                        f"{exp_id}: no RAM/VRAM profile for {key!r} — it will "
                        f"run with every job at once unless you pass "
                        f"--max-parallel. Measure it with "
                        f"`fugue profile --filter {key}`"
                    )

        for registry, used, params in (
            (MODELS, used_models, ("n_classes", "in_shape")),
            (DATASETS, used_datasets, ("root", "download")),
        ):
            for name, exp_ids in used.items():
                if why := registry.why_not_callable(name, *params):
                    who = ", ".join(dict.fromkeys(exp_ids))
                    errors.append(f"{who}: {registry.kind} {name!r} {why}")

        total = len(Registries.RUNS)
        print(f"\nValidating {total} experiments ...")
        print(f"  models registered   : {len(models)}")
        print(f"  datasets registered : {len(datasets)}")
        # On a host with no CUDA there is no card, so every pair reads as
        # unprofiled: the warnings below say more about this machine than about
        # the registry. Make that explicit.
        from fugue.helpers.hardware import HardwareInfo

        try:
            HardwareInfo.get_gpu_key()
            origin = ""
        except Exception:
            origin = " (no CUDA here — check on the GPU host)"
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


def _exit_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit, so a stopped run still cleans up.

    Python's default ends the process without running a single ``finally``: the
    MPS daemon stayed up and the GPU in EXCLUSIVE_PROCESS, and the next Ray run
    refused to start. Only in this process: a forked child that inherits the
    handler dies the default way.
    """
    owner = os.getpid()

    def _handler(signum: int, frame: Any) -> None:
        if os.getpid() != owner:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        # Once: the teardown it triggers must not be interrupted by a second.
        signal.signal(signum, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)


def execute(args: argparse.Namespace) -> int:
    """Run one experiment, or a whole matrix of them — ``fugue run``.

    Handed a parsed command line by ``core/parser.py``, which is where the
    entry point lives: building the parser costs nothing and importing this
    module costs torch, so the two are on either side of the split.

    One cell runs here, in this process. More than one — several experiments,
    strategies, compile modes, feature settings, or repeated passes — goes to
    ``core.campaign``, which spawns a fresh process per cell for the same
    reason the shell scripts did: every measurement in this project assumes a
    cold TorchInductor cache and a clean CUDA context.
    """
    from fugue.core import campaign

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
            f"(a range follows `fugue list` order, low to high, e.g. demo-ensemble:demo-hpo)"
        )

    # A matrix whenever there is more than one cell, or anything the in-process
    # path cannot provide: repeated passes, resume, and retries/watchdog — all
    # three need a child process per cell to be able to kill and re-run one.
    if len(cells) > 1 or args.passes > 1 or args.resume or args.retries > 1:
        # Each cell carries every option it needs: RunOptions.argv rebuilds
        # its command line from the declarations, ad-hoc definition included.
        return campaign.run_matrix(
            campaign.Matrix(
                cells=cells,
                passes=args.passes,
                retries=args.retries,
                resume=args.resume,
                since=args.since,
            )
        )

    _exit_on_sigterm()
    cell = cells[0]
    # Once, here, before anything builds a model: the backend mode is a
    # property of the process, and `Utils.set_seed` runs per job inside the
    # strategies where nothing knows what the run was asked for. MPS clients,
    # Ray workers and the unified model's helper process get it, with this
    # process's intra-op thread count, in their `UnitOptions`.
    from fugue.helpers.utils import Utils

    Utils.set_determinism(bool(cell.deterministic))
    if get_strategy(cell.executor).features:
        print(f"  [{cell.executor}/features] {cell.features_csv}")

    ExperimentRunner().run(cell)
    return 0
