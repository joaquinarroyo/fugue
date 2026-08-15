#!/usr/bin/env python3
"""Compare optimizer-step cost on the GPU: fused PyTorch vs the stacked variants.

WHY THIS EXISTS. CPU microbenchmarks mispredicted this twice. They estimated
4-6% end-to-end and the real cost on E14 was 10.8%; they rated one variant at
1.11x and E12 came back at +30%. The reason is that on CPU there are no kernel
launches to save, and launch overhead is exactly what separates a per-parameter
Python loop (~8 ops x 62 tensors for ResNet-18) from batched ``foreach`` calls.

So this measures on the device that matters, with explicit synchronisation.

Usage (needs a GPU):
    python -m scripts.bench_stacked_optim
    python -m scripts.bench_stacked_optim --variant path/to/other_stacked_optim.py
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from typing import Any

import torch

from core.stacked_optim import StackedAdam, per_submodel_tensor
from helpers.registries import Registries

# (model, K) pairs mirroring the HPO buckets that actually hit this path.
CASES = [("resnet18", 3), ("resnet18", 6), ("mobilenet_v3_small", 3), ("simplecnn", 4)]


def load_variant(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("variant", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.StackedAdam


def bench(opt: torch.optim.Optimizer, params: list[torch.Tensor], n: int = 50) -> float:
    """Median ms per step, with the device drained before and after timing."""
    for p in params:
        p.grad = torch.randn_like(p) * 0.01
    for _ in range(10):
        opt.step()
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", help="another stacked_optim.py to compare against")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    other = load_variant(args.variant) if args.variant else None
    dev = torch.device("cuda")
    print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__}\n")

    header = f"{'model':20s} {'K':>2s} {'tensors':>7s} {'fused':>9s} {'current':>9s}"
    if other:
        header += f" {'variant':>9s}"
    print(header)

    for name, k in CASES:
        module = Registries.build_module(name, 10, (3, 32, 32))
        params = [
            torch.nn.Parameter(
                torch.stack([p.detach().clone() for _ in range(k)]).to(dev)
            )
            for p in module.parameters()
        ]
        dtype = params[0].dtype

        def vecs(k: int = k, dtype: torch.dtype = dtype) -> dict[str, torch.Tensor]:
            return {
                "lr": per_submodel_tensor(
                    [1e-4 * (i + 1) for i in range(k)], dev, dtype
                ),
                "beta1": per_submodel_tensor([0.9] * k, dev, dtype),
                "beta2": per_submodel_tensor([0.999] * k, dev, dtype),
                "eps": per_submodel_tensor([1e-8] * k, dev, dtype),
                "weight_decay": per_submodel_tensor([1e-2] * k, dev, dtype),
            }

        fused = torch.optim.AdamW([{"params": params, "lr": 1e-3}], lr=1e-3, fused=True)
        t_fused = bench(fused, params)
        t_cur = bench(StackedAdam(params, **vecs()), params)
        row = f"{name:20s} {k:2d} {len(params):7d} {t_fused:8.3f}m {t_cur:8.3f}m"
        if other:
            t_other = bench(other(params, **vecs()), params)
            row += f" {t_other:8.3f}m"
        print(row)
        ratios = f"{'':20s} {'':2s} {'':7s} {'1.00x':>9s} {t_cur / t_fused:8.2f}x"
        if other:
            ratios += f" {t_other / t_fused:8.2f}x"
        print(ratios)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
