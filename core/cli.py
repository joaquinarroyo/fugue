"""CLI for running benchmark experiments."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Pin the TorchInductor cache dir BEFORE torch is imported (helpers.registries
# pulls in torch, and inductor resolves/memoizes its cache dir at import time).
# ExperimentRunner.run wipes this dir before each compiled run so torch.compile
# warmup is measured cold and repeated runs stay comparable.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/tesina_inductor")

from helpers.registries import Registries

if TYPE_CHECKING:
    from core.executors import ExecutionStrategy
    from core.workloads import WorkloadStrategy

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
        from helpers.artifacts import ArtifactManager

        # Add metadata to group_metrics
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        group_metrics["exp_id"] = exp_id
        group_metrics["mode"] = self._mode
        group_metrics["size"] = self._exp_config.get("size")
        group_metrics["timestamp"] = timestamp
        group_id = group_metrics["group_id"]

        # Create output directory: runs/{exp_id}/{timestamp}/
        group_dir = Path("runs") / exp_id / timestamp

        # Save individual run artifacts
        for result in results:
            if "error" in result:
                print(f"  [ERROR] {result.get('job_id')}: {result.get('error')}")
                continue

            job_id = result.get("job_id", "unknown")
            run_dir = group_dir / job_id

            if save_results:
                ArtifactManager.save_run(
                    run_dir, result, num_workers=group_metrics.get("num_workers")
                )
                ArtifactManager.append_individual(
                    result,
                    group_id=group_id,
                    executor=executor_name,
                    num_workers=group_metrics.get("num_workers"),
                )
                print(f"  Saved: {job_id}")

        # Print summary
        print(f"\n{'=' * 50}")
        print(f"T_group: {group_metrics['T_group']:.2f}s")
        print(f"Throughput: {group_metrics['throughput_group']:.1f} samples/s")
        print(f"Energy: {group_metrics['energy_group']:.1f} J")

        # Save group-level metrics and master CSVs
        if save_results:
            ArtifactManager.save_group(group_dir, group_id, group_metrics, results)
            ArtifactManager.append_group(group_metrics, results)
            print(f"Group: {group_id}")
            print(f"Output: {group_dir}")
            print("Master CSVs: runs/master_individual.csv, runs/master_groups.csv")

        return group_id, group_dir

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
        unn_features=None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Run a complete experiment: configure, generate jobs, and execute.

        Args:
            exp_id: Experiment ID (e.g., "E01")
            executor_name: Name of executor ("seq", "mp", "ray", "unifiednn")
            gpu_index: CUDA device index
            seed: Random seed for reproducibility
            split_seed: Seed for data splitting
            save_results: Whether to save results to disk
            scheduler: Ray Tune trial scheduler for HPO+ray runs (fifo, asha, median, hyperband)

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        from core.executors import (
            MPSExecutor,
            RayExecutor,
            SequentialExecutor,
            UnifiedNNExecutor,
        )
        from core.workloads import (
            CVWorkload,
            EnsembleWorkload,
            HPOWorkload,
            MultiModelWorkload,
        )

        # Configure experiment
        self.configure_experiment(exp_id)

        # Set workload strategy based on experiment type
        match self._mode:
            case "ensemble":
                self.set_workload_strategy(EnsembleWorkload())
            case "cv":
                self.set_workload_strategy(CVWorkload())
            case "hpo":
                self.set_workload_strategy(HPOWorkload())
            case "multi_model":
                self.set_workload_strategy(MultiModelWorkload())
            case _:
                raise ValueError(
                    f"Unknown experiment type: {self._mode} for experiment {exp_id}"
                )

        # Set executor strategy
        match executor_name:
            case "seq":
                self.set_executor_strategy(SequentialExecutor())
            case "mp":
                self.set_executor_strategy(MPSExecutor())
            case "ray":
                self.set_executor_strategy(RayExecutor(scheduler=scheduler))
            case "unifiednn":
                self.set_executor_strategy(UnifiedNNExecutor(features=unn_features))
            case _:
                raise ValueError(f"Unknown executor: {executor_name}")

        # Cold TorchInductor cache per invocation. Each benchmark run measures
        # torch.compile warmup from scratch, so repeated runs are comparable and
        # no experiment reuses another's compiled kernels (a warm cross-run cache
        # silently understated compile times, especially for short runs). Pin the
        # cache dir explicitly — executors os.environ.setdefault to it and Ray
        # actors inherit it — then wipe it before any compilation. The cache
        # still warms WITHIN a run (shared across the group's jobs / actors);
        # only cross-invocation reuse is eliminated.
        cache_dir = os.environ.setdefault(
            "TORCHINDUCTOR_CACHE_DIR", "/tmp/tesina_inductor"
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
                summary = ", ".join(f"{e['name']}/{e['dataset']}" for e in entries)
                print(f"\n{k}: [{summary}] ({v['type']})")
            else:
                print(f"\n{k}: {v['dataset']} + {v['model']} ({v['type']})")
                print(
                    f"   batch_size={v['batch_size']}, epochs={v['epochs']}, lr={v['lr']}"
                )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Extracted so tests can introspect the parser contract without spawning a
    subprocess or running an actual experiment.
    """
    p = argparse.ArgumentParser(description="GPU Concurrency Benchmark CLI")
    p.add_argument("--list", action="store_true", help="List available experiments")
    p.add_argument("--exp", type=str, help="Experiment ID to run (e.g., E01)")
    p.add_argument(
        "--exec",
        dest="executor",
        type=str,
        default="seq",
        choices=["seq", "mp", "ray", "unifiednn"],
        help="Execution strategy",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    p.add_argument("--gpu", type=int, default=0, help="GPU ID to use (default: 0)")
    p.add_argument("--split-seed", type=int, default=0, help="Seed for data splitting")
    p.add_argument(
        "--no-save-results", action="store_true", help="Whether to save results to disk"
    )
    p.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help="Apply torch.compile to models (T4 kernel fusion, requires PyTorch 2.0+)",
    )
    p.add_argument(
        "--scheduler",
        type=str,
        default="fifo",
        choices=["fifo", "asha", "median", "hyperband"],
        help="Ray Tune trial scheduler for HPO+ray runs (default: fifo)",
    )
    # UnifiedNN ablation flags.  Master switch flips all enable-* defaults to
    # False; individual --enable-*/--no-enable-* still override.  Each flag
    # defaults to None so we can detect "user did not pass it" and resolve
    # against the master switch below.
    p.add_argument(
        "--unifiednn-baseline",
        action="store_true",
        default=False,
        help=(
            "Disable every UnifiedNN extension (paper-equivalent baseline). "
            "Individual --enable-* flags can re-activate features one by one."
        ),
    )
    for name, helptext in [
        (
            "vectorized-fwd",
            "vectorized forward via torch.vmap (single batched kernel for K>1 buckets)",
        ),
        ("streams", "per-bucket ambient CUDA streams for inter-bucket parallelism"),
        ("fused-loss", "single fused CE/MSE kernel over (K*B, C)"),
    ]:
        p.add_argument(
            f"--enable-{name}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"Enable UnifiedNN feature: {helptext} (default: on, off in --unifiednn-baseline)",
        )
    return p


def main() -> None:
    """Main CLI entry point for running benchmark experiments."""
    p = build_parser()
    args = p.parse_args()

    if args.list:
        ExperimentRunner.list_experiments()
        return

    if not args.exp:
        raise SystemExit("Missing --exp (use --list to see options)")

    # Resolve UnifiedNN ablation features. Start from dataclass defaults
    # (UnifiedNNFeatures()) or baseline (all-off) when --unifiednn-baseline
    # is set, then override individual flags that were explicitly passed.
    from dataclasses import replace

    from core.unifiednn import UnifiedNNFeatures

    base = (
        UnifiedNNFeatures.baseline() if args.unifiednn_baseline else UnifiedNNFeatures()
    )
    overrides: dict[str, bool] = {}
    if args.enable_vectorized_fwd is not None:
        overrides["vectorized_fwd"] = args.enable_vectorized_fwd
    if args.enable_streams is not None:
        overrides["streams"] = args.enable_streams
    if args.enable_fused_loss is not None:
        overrides["fused_loss"] = args.enable_fused_loss
    unn_features = replace(base, **overrides) if overrides else base
    if args.executor == "unifiednn":
        print(f"  [unifiednn/features] {unn_features.to_csv_str()}")

    # Create runner and execute experiment
    runner = ExperimentRunner()
    runner.run(
        exp_id=args.exp,
        executor_name=args.executor,
        gpu_index=args.gpu,
        seed=args.seed,
        split_seed=args.split_seed,
        save_results=not args.no_save_results,
        compile=args.compile,
        scheduler=args.scheduler,
        unn_features=unn_features,
    )


if __name__ == "__main__":
    main()
