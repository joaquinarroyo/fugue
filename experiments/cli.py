"""CLI for running benchmark experiments."""

from __future__ import annotations

import argparse
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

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


def parse_search_space(s: str) -> Dict[str, List[Any]]:
    """
    Parse a CLI search-space string into a dict of lists.

    Format example: "lr=1e-4,3e-4;batch_size=64,128"
    Returns: {"lr": [1e-4, 3e-4], "batch_size": [64, 128]}
    """
    space: Dict[str, List[Any]] = {}
    for chunk in s.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, vals = chunk.split("=")
        name = name.strip()
        items = []
        for v in vals.split(","):
            v = v.strip()
            try:
                if "." in v or "e" in v.lower():
                    items.append(float(v))
                else:
                    items.append(int(v))
            except ValueError:
                items.append(v)
        space[name] = items
    return space


def list_experiments():
    """Display available experiments."""
    print("\nAvailable experiments:")
    for k, v in Registries.RUNS.items():
        print(f"\n{k}: {v['dataset']} + {v['model']} ({v['type']})")
        print(f"   batch_size={v['batch_size']}, epochs={v['epochs']}, lr={v['lr']}")


def main():
    p = argparse.ArgumentParser(description="GPU Concurrency Benchmark CLI")
    p.add_argument("--list", action="store_true", help="List available experiments")
    p.add_argument("--exp", type=str, help="Experiment ID (E01-E07)")
    p.add_argument(
        "--exec",
        dest="executor",
        type=str,
        default="seq",
        choices=["seq", "mp", "ray", "unifiednn"],
        help="Execution strategy",
    )
    p.add_argument("--k", type=int, default=3, help="K folds/repeats")
    p.add_argument(
        "--search-type",
        type=str,
        choices=["grid", "random"],
        default="grid",
        help="HPO search type",
    )
    p.add_argument(
        "--search-space",
        type=str,
        default="",
        help="HPO search space (e.g. 'lr=1e-4,3e-4;batch_size=64,128')",
    )
    p.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Number of trials for random search",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers per job (default: auto)",
    )
    p.add_argument("--split-seed", type=int, default=0)

    args = p.parse_args()

    if args.list:
        list_experiments()
        return

    if not args.exp:
        raise SystemExit("Missing --exp (use --list to see options)")

    # Import here to avoid slow startup for --list
    from experiments.executors import (
        exec_multiproc,
        exec_ray,
        exec_sequential,
        exec_unifiednn,
    )
    from experiments.workloads import cv_jobs, hpo_jobs, training_jobs
    from helpers.artifacts import ArtifactManager

    exp_config = Registries.RUNS[args.exp]
    mode = exp_config.get("type", "training")

    # Build jobs based on experiment type
    if mode == "training":
        jobs = training_jobs(args.exp, repeats=args.k, split_seed=args.split_seed)
    elif mode == "cv":
        jobs = cv_jobs(args.exp, k=args.k, split_seed=args.split_seed)
    elif mode == "hpo":
        custom_space = (
            parse_search_space(args.search_space) if args.search_space else None
        )
        jobs = hpo_jobs(
            args.exp,
            search_type=args.search_type,
            n_trials=args.n_trials,
            split_seed=args.split_seed,
            space=custom_space,
        )
    else:
        raise ValueError(f"Unknown experiment type: {mode}")

    print(
        f"\n[Benchmark] Running {args.exp} ({mode}) with {len(jobs)} jobs using {args.executor}"
    )

    # Execute
    if args.executor == "seq":
        results, group_metrics = exec_sequential(
            jobs, gpu_index=args.gpu, seed=args.seed
        )
    elif args.executor == "mp":
        nw_mp = args.num_workers  # None = auto-detect in train_one
        results, group_metrics = exec_multiproc(
            jobs, gpu_index=args.gpu, seed=args.seed, num_workers=nw_mp
        )
    elif args.executor == "ray":
        results, group_metrics = exec_ray(jobs, gpu_index=args.gpu, seed=args.seed)
    elif args.executor == "unifiednn":
        results, group_metrics = exec_unifiednn(
            jobs, gpu_index=args.gpu, seed=args.seed
        )
    else:
        raise ValueError(f"Unknown executor: {args.executor}")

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

        ArtifactManager.save_run(run_dir, result)
        ArtifactManager.append_individual(
            result,
            group_id=group_id,
            executor=args.executor,
        )
        print(f"  Saved: {job_id}")

    # Save group summary
    ArtifactManager.save_group(group_dir, group_id, group_metrics, results)
    ArtifactManager.append_group(group_metrics)

    # Print summary
    print(f"\n{'='*50}")
    print(f"Group: {group_id}")
    print(f"T_group: {group_metrics['T_group']:.2f}s")
    print(f"Throughput: {group_metrics['throughput_group']:.1f} samples/s")
    print(f"Energy: {group_metrics['energy_group']:.1f} J")
    print(f"Output: {group_dir}")
    print(f"Master CSVs: runs/master_individual.csv, runs/master_groups.csv")


if __name__ == "__main__":
    main()
