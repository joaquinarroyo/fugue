#!/usr/bin/env python3
"""A/B benchmark for the vmap BatchNorm running-stat strategies.

Three implementations of ``core.unifiednn._native_bn`` are compared by
monkey-patching the module global (the ``Float32BatchNorm*`` classes resolve
it at call time, so the patch reaches the real ``MultiModel`` vmap path):

``frozen``
    The original buggy version: running stats cast to the activation dtype,
    so the kernel's in-place update lands on a temporary and the buffers stay
    at (0, 1).  Included as the speed floor and as a control — the
    correctness section must flag it as broken.
``promote``
    Activations promoted to fp32 so the kernel can write the real fp32
    buffers.  Correct, but runs BatchNorm in fp32 under AMP.
``manual``
    Whatever ``core.unifiednn`` currently ships.  The proposed variant calls
    the kernel with ``running_*=None`` (so it stays in the activation dtype)
    and applies PyTorch's momentum update to the fp32 buffers by hand.

Two measurements:

* **correctness** — parameters frozen, N forward passes over a stacked
  BatchNorm-only bucket, running stats compared against stock
  ``nn.BatchNorm2d`` modules fed exactly the same inputs.  Freezing the
  parameters is what makes this an exact comparison: every variant and the
  reference see identical activations, so any difference is attributable to
  the running-stat update alone.
* **speed** — full train steps (fwd + bwd + SGD) on the real ``MultiModel``
  vmap path, mirroring E01 (K=3 resnet18, B=128, CIFAR-shaped input, AMP),
  plus an isolated BatchNorm-only step so the end-to-end delta can be
  attributed.  Variants are interleaved across repeats to absorb clock and
  thermal drift.

Usage on the VM:

    python scripts/bench_bn_vmap_variants.py
    python scripts/bench_bn_vmap_variants.py --steps 60 --repeats 9
    python scripts/bench_bn_vmap_variants.py --variants promote,manual
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Callable

import torch
import torch.nn as nn

import core.unifiednn as unn
from core.unifiednn import MultiModel
from helpers.registries import Registries

BnFn = Callable[
    [
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        bool,
        float,
        float,
    ],
    torch.Tensor,
]


def bn_frozen(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
) -> torch.Tensor:
    """Original buggy implementation: buffers cast to the activation dtype."""
    dt = x.dtype
    with torch.amp.autocast("cuda", enabled=False):
        out, _, _ = torch.native_batch_norm(
            x,
            weight.to(dt) if weight is not None else None,
            bias.to(dt) if bias is not None else None,
            running_mean.to(dt) if running_mean is not None else None,
            running_var.to(dt) if running_var is not None else None,
            training,
            momentum,
            eps,
        )
    return out


def bn_promote(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
) -> torch.Tensor:
    """First correct fix: promote the activations so the buffers stay fp32."""
    dt = x.dtype
    with torch.amp.autocast("cuda", enabled=False):
        out, _, _ = torch.native_batch_norm(
            x.float(),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        )
    return out.to(dt)


VARIANTS: dict[str, BnFn] = {
    "frozen": bn_frozen,
    "promote": bn_promote,
    "manual": unn._native_bn,
}


def install(name: str) -> None:
    unn._native_bn = VARIANTS[name]  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# correctness
# ---------------------------------------------------------------------------


def check_running_stats(
    name: str,
    device: torch.device,
    *,
    k: int,
    batch: int,
    channels: int,
    hw: int,
    steps: int,
    amp: bool,
    compile_: bool = False,
) -> tuple[float, float, bool]:
    """Return (max |d running_mean|, max relative |d running_var|, moved)."""
    install(name)
    torch.manual_seed(0)
    bns: list[nn.BatchNorm2d] = []
    models: list[nn.Module] = []
    for i in range(k):
        bn = nn.BatchNorm2d(channels)
        with torch.no_grad():
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.2, 0.2)
            bn.running_mean.fill_(0.1 * i)
            bn.running_var.fill_(1.0 + 0.1 * i)
        bns.append(bn)
        models.append(nn.Sequential(bn))
    ref_bns = [nn.BatchNorm2d(channels).to(device).train() for _ in range(k)]
    for i in range(k):
        ref_bns[i].load_state_dict(bns[i].state_dict())

    multi = MultiModel(
        [m.to(device) for m in models], task="classification", use_vmap=True
    ).to(device)
    multi.train()
    if not multi._use_vmap:
        raise RuntimeError("this check needs the vmap path (K > 1)")
    if compile_:
        # The real executor compiles this exact method.  Worth checking:
        # functionalisation could silently drop the manual buffer mutation,
        # which is the same failure mode as the original bug.
        multi.forward_per_sub = torch.compile(  # type: ignore[method-assign]
            multi.forward_per_sub, mode="reduce-overhead"
        )

    dtype = torch.float16 if amp else torch.float32
    torch.manual_seed(1)
    with torch.no_grad():
        for _ in range(steps):
            xs = torch.randn(k, batch, channels, hw, hw, device=device) * 3.0 + 1.0
            with torch.amp.autocast("cuda", enabled=amp):
                multi.forward_per_sub(xs)
            for i in range(k):
                ref_bns[i](xs[i].to(dtype))

    stats = {n: b for n, b in multi.named_buffers() if "running" in n}
    got_mean = next(b for n, b in stats.items() if "mean" in n)
    got_var = next(b for n, b in stats.items() if "var" in n)
    exp_mean = torch.stack([b.running_mean for b in ref_bns])
    exp_var = torch.stack([b.running_var for b in ref_bns])

    d_mean = (got_mean.float() - exp_mean).abs().max().item()
    d_var = ((got_var.float() - exp_var).abs() / exp_var.abs()).max().item()
    moved = bool((got_var.float() - 1.0).abs().max().item() > 1e-6)
    return d_mean, d_var, moved


# ---------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------


def build_bucket(
    name: str,
    device: torch.device,
    *,
    model: str,
    k: int,
) -> tuple[MultiModel, torch.optim.Optimizer]:
    install(name)
    torch.manual_seed(0)
    if model == "bn_only":
        mods: list[nn.Module] = [nn.Sequential(nn.BatchNorm2d(64)) for _ in range(k)]
    else:
        mods = [Registries.build_module(model, 10, (3, 32, 32)) for _ in range(k)]
    multi = MultiModel([m.to(device) for m in mods], task="classification").to(device)
    multi.train()
    opt = torch.optim.SGD(multi.parameters(), lr=0.01, momentum=0.9)
    return multi, opt


def time_steps(
    name: str,
    device: torch.device,
    *,
    model: str,
    k: int,
    batch: int,
    steps: int,
    warmup: int,
    amp: bool,
    compile_: bool = False,
) -> tuple[float, float]:
    """Return (mean ms/step, peak MiB allocated)."""
    multi, opt = build_bucket(name, device, model=model, k=k)
    if compile_:
        multi.forward = torch.compile(  # type: ignore[method-assign]
            multi.forward, mode="reduce-overhead"
        )
    scaler = torch.amp.GradScaler("cuda") if amp else None
    if model == "bn_only":
        x = torch.randn(batch, 64, 32, 32, device=device)
        target: torch.Tensor | None = None
    else:
        x = torch.randn(batch, 3, 32, 32, device=device)
        target = torch.randint(0, 10, (batch,), device=device)

    def one_step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            out = multi.forward(x)
            loss = (
                out.float().pow(2).mean()
                if target is None
                else nn.functional.cross_entropy(
                    out.reshape(-1, out.shape[-1]),
                    target.repeat(multi._K),
                )
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1024**2
    torch.cuda.empty_cache()
    return elapsed / steps * 1000.0, peak


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="frozen,promote,manual")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument(
        "--compile",
        action="store_true",
        help="wrap the vmap forward in torch.compile(mode='reduce-overhead'), "
        "as the executor does with --compile",
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: this benchmark needs a GPU (run it on the VM)")
        return 2
    device = torch.device("cuda")
    amp = not args.no_amp
    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    for n in names:
        if n not in VARIANTS:
            print(f"ERROR: unknown variant {n!r} (have {list(VARIANTS)})")
            return 2

    print(
        f"torch {torch.__version__} | cuda {torch.version.cuda} | "
        f"{torch.cuda.get_device_name(0)} | amp={amp} | compile={args.compile}"
    )

    print("\n=== correctness: running stats vs stock nn.BatchNorm2d ===")
    print("(parameters frozen, identical inputs; 'moved' False == the old bug)")
    for n in names:
        d_mean, d_var, moved = check_running_stats(
            n,
            device,
            k=args.k,
            batch=args.batch,
            channels=64,
            hw=32,
            steps=20,
            amp=amp,
            compile_=args.compile,
        )
        verdict = "BROKEN (frozen at init)" if not moved else "ok"
        print(
            f"  {n:8s} max|d mean|={d_mean:.3e}  max rel|d var|={d_var:.3e}  {verdict}"
        )

    for model in ("bn_only", args.model):
        label = "BatchNorm only" if model == "bn_only" else model
        print(f"\n=== speed: {label}, K={args.k}, B={args.batch} ===")
        samples: dict[str, list[float]] = {n: [] for n in names}
        peaks: dict[str, float] = {}
        for r in range(args.repeats):
            for n in names:
                ms, peak = time_steps(
                    n,
                    device,
                    model=model,
                    k=args.k,
                    batch=args.batch,
                    steps=args.steps,
                    warmup=args.warmup if r == 0 else 3,
                    amp=amp,
                    compile_=args.compile,
                )
                samples[n].append(ms)
                peaks[n] = peak
        base = statistics.median(samples[names[-1]])
        for n in names:
            xs = sorted(samples[n])
            med = statistics.median(xs)
            print(
                f"  {n:8s} median={med:8.3f} ms/step  min={xs[0]:8.3f}  "
                f"max={xs[-1]:8.3f}  peak={peaks[n]:7.1f} MiB  "
                f"x{med / base:5.3f} vs {names[-1]}"
            )
        if "promote" in samples and "manual" in samples:
            d = statistics.median(samples["promote"]) - statistics.median(
                samples["manual"]
            )
            print(
                f"  -> manual saves {d:.3f} ms/step "
                f"({100 * d / statistics.median(samples['promote']):.1f}%) on {label}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
