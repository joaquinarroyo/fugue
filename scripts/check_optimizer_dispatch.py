#!/usr/bin/env python3
"""Report which optimizer each experiment's buckets end up using.

WHY THIS EXISTS. Vectorising the per-sub-model hyperparameters added a second
code path. It must engage *only* where the jobs of a bucket actually disagree
-- HPO sweeping lr -- and leave every other experiment on PyTorch's stock fused
optimizer, byte for byte as before. This walks the real job lists through the
real bucketing and prints what gets built, instead of reasoning about it.

Runs anywhere: it never trains, it only builds the optimizer.

Usage:
    python -m scripts.check_optimizer_dispatch
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from core.unifiednn import _build_bucket_optimizer, group_by_homogeneity
from core.workloads import (
    CVWorkload,
    EnsembleWorkload,
    HPOWorkload,
    WorkloadStrategy,
)

REGISTRY = Path("registry/experiments.json")
STACKED = {"StackedAdam", "StackedSGD"}


class _FakeMulti:
    """Stands in for MultiModel: the builder only needs these two things."""

    def __init__(self, use_vmap: bool, k: int) -> None:
        self._use_vmap = use_vmap
        self._k = k
        self.models = [torch.nn.Linear(2, 2) for _ in range(k)]

    def parameters(self) -> list[torch.nn.Parameter]:
        # Shape [K, ...] mirrors what stack_module_state produces.
        return [torch.nn.Parameter(torch.zeros(self._k, 4, 4))]


def jobs_for(exp_id: str, cfg: dict) -> list:
    kind = cfg.get("type")
    strategies: dict[str, WorkloadStrategy] = {
        "ensemble": EnsembleWorkload(),
        "cv": CVWorkload(),
        "hpo": HPOWorkload(),
    }
    strategy = strategies.get(str(kind))
    if strategy is None:
        return []
    return strategy.generate_jobs(exp_id, split_seed=42, compile=False)


def main() -> int:
    registry = json.loads(REGISTRY.read_text())
    print(f"{'exp':5s} {'tipo':12s} {'buckets':>7s}  optimizadores construidos")
    changed: list[str] = []

    for exp_id in sorted(registry):
        cfg = registry[exp_id]
        try:
            jobs = jobs_for(exp_id, cfg)
        except Exception as exc:  # noqa: BLE001 - registry entries vary
            print(f"{exp_id:5s} {str(cfg.get('type')):12s} {'-':>7s}  omitido: {exc}")
            continue
        if not jobs:
            print(
                f"{exp_id:5s} {str(cfg.get('type')):12s} {'-':>7s}  sin jobs vectorizables"
            )
            continue

        buckets = group_by_homogeneity(jobs)
        names = []
        for bucket in buckets:
            multi = _FakeMulti(use_vmap=len(bucket) > 1, k=len(bucket))
            opt = _build_bucket_optimizer(
                bucket,
                multi,  # type: ignore[arg-type]  # duck-typed stand-in, see _FakeMulti
                torch.device("cpu"),
            )
            name = type(opt).__name__
            # The stacked classes are wrappers; what actually performs the
            # update is the inner torch.optim, and that is what must stay
            # unchanged (AdamW for the HPO experiments, not Adam).
            inner = getattr(opt, "_inner", None)
            if inner is not None:
                name += f"[{type(inner).__name__}]"
            names.append(f"{name}(K={len(bucket)})")
        if any(n.startswith(tuple(STACKED)) for n in names):
            changed.append(exp_id)
        print(
            f"{exp_id:5s} {str(cfg.get('type')):12s} {len(buckets):7d}  "
            + ", ".join(sorted(set(names)))
        )

    print(f"\nusan el camino nuevo: {', '.join(changed) if changed else 'ninguno'}")
    print(
        f"siguen en el camino de PyTorch: {len(registry) - len(changed)} de {len(registry)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
