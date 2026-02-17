"""CLI for running benchmark experiments."""

from __future__ import annotations

import argparse
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from helpers.registries import Registries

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


def list_experiments():
    """
    Display available experiments from the registry.
    """
    print("\nAvailable experiments:")
    for k, v in Registries.RUNS.items():
        print(f"\n{k}: {v['dataset']} + {v['model']} ({v['type']})")
        print(f"   batch_size={v['batch_size']}, epochs={v['epochs']}, lr={v['lr']}")


def main():
    """
    Main CLI entry point for running benchmark experiments.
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
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers per job (default: auto)",
    )
    p.add_argument("--split-seed", type=int, default=0, help="Seed for data splitting")
    p.add_argument(
        "--no-save-results", action="store_true", help="Whether to save results to disk"
    )
    args = p.parse_args()

    if args.list:
        list_experiments()
        return

    if not args.exp:
        raise SystemExit("Missing --exp (use --list to see options)")

    # Import here to avoid slow startup for --list
    from experiments.executors import (
        SequentialExecutor,
        MPSExecutor,
        RayExecutor,
        UnifiedNNExecutor,
    )
    from experiments.workloads import TrainingWorkload, CVWorkload, HPOWorkload
    from helpers.artifacts import ArtifactManager

    # Build jobs based on experiment type
    exp_config = Registries.RUNS[args.exp]
    mode = exp_config.get("type", None)
    match mode:
        case "training":
            workload = TrainingWorkload()
        case "cv":
            workload = CVWorkload()
        case "hpo":
            workload = HPOWorkload()
        case _:
            raise ValueError(
                f"Unknown experiment type: {mode} for experiment {args.exp}"
            )

    kwargs: dict[str, Any] = {"split_seed": args.split_seed}
    jobs = workload.generate_jobs(args.exp, **kwargs)

    print(
        f"\n[Benchmark] Running {args.exp} ({mode}) with {len(jobs)} jobs using '{args.executor}' executor\n"
    )

    # Execute
    match args.executor:
        case "seq":
            executor = SequentialExecutor()
        case "mp":
            executor = MPSExecutor()
        case "ray":
            executor = RayExecutor()
        case "unifiednn":
            executor = UnifiedNNExecutor()
        case _:
            raise ValueError(
                f"Unknown executor: {args.executor} for experiment {args.exp}"
            )

    results, group_metrics = executor.execute(
        jobs=jobs,
        gpu_index=args.gpu,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    # Add metadata to group_metrics
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    group_metrics["exp_id"] = args.exp
    group_metrics["mode"] = mode
    group_metrics["timestamp"] = timestamp
    group_id = group_metrics["group_id"]

    # Create output directory: runs/{exp_id}/{timestamp}/
    group_dir = Path("runs") / args.exp / timestamp

    # Save individual run artifacts
    for result in results:
        if "error" in result:
            print(f"  [ERROR] {result.get('job_id')}: {result.get('error')}")
            continue

        job_id = result.get("job_id", "unknown")
        run_dir = group_dir / job_id

        if not args.no_save_results:
            ArtifactManager.save_run(run_dir, result)
            ArtifactManager.append_individual(
                result,
                group_id=group_id,
                executor=args.executor,
            )
            print(f"  Saved: {job_id}")

    # Print summary
    print(f"\n{'='*50}")
    print(f"T_group: {group_metrics['T_group']:.2f}s")
    print(f"Throughput: {group_metrics['throughput_group']:.1f} samples/s")
    print(f"Energy: {group_metrics['energy_group']:.1f} J")

    # Save group-level metrics and master CSVs
    if not args.no_save_results:
        ArtifactManager.save_group(group_dir, group_id, group_metrics, results)
        ArtifactManager.append_group(group_metrics)
        print(f"Group: {group_id}")
        print(f"Output: {group_dir}")
        print(f"Master CSVs: runs/master_individual.csv, runs/master_groups.csv")


if __name__ == "__main__":
    main()
