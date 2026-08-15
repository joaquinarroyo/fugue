#!/usr/bin/env python3
"""Validate the stacked optimizers against per-model ``torch.optim``.

The test: K models with identical initialisation, each with ITS OWN learning
rate (and other hyperparameters). Train them two ways and compare final weights:

  reference -- K separate models, each with its own ``torch.optim`` and lr
  stacked   -- one ``[K, ...]`` tensor driven by core.stacked_optim

If they agree, vectorising the hyperparameters is exact. The degenerate case
(all lrs equal) is included to confirm nothing changes versus the current path.

Runs on CPU, no GPU needed.

Usage:
    python -m scripts.smoke_stacked_optim
"""

from __future__ import annotations

import torch

from core.stacked_optim import StackedAdam, StackedSGD, per_submodel_tensor

K = 4
STEPS = 25
DIM_IN, DIM_HIDDEN, DIM_OUT = 6, 8, 3


def _models(seed: int) -> list[torch.nn.Module]:
    models = []
    for i in range(K):
        torch.manual_seed(seed + i)
        models.append(
            torch.nn.Sequential(
                torch.nn.Linear(DIM_IN, DIM_HIDDEN),
                torch.nn.Tanh(),
                torch.nn.Linear(DIM_HIDDEN, DIM_OUT),
            )
        )
    return models


def _batches(seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(seed)
    return [
        (torch.randn(K, 5, DIM_IN), torch.randn(K, 5, DIM_OUT)) for _ in range(STEPS)
    ]


def _reference(lrs: list[float], hp: dict, family: str) -> list[list[torch.Tensor]]:
    """Train K separate models, each with its own optimizer."""
    models = _models(0)
    opts: list[torch.optim.Optimizer] = []
    for i, m in enumerate(models):
        if family == "sgd":
            opts.append(
                torch.optim.SGD(
                    m.parameters(),
                    lr=lrs[i],
                    momentum=hp["momentum"][i],
                    weight_decay=hp["weight_decay"][i],
                )
            )
        else:
            opts.append(
                torch.optim.AdamW(
                    m.parameters(),
                    lr=lrs[i],
                    betas=(hp["beta1"][i], hp["beta2"][i]),
                    eps=hp["eps"][i],
                    weight_decay=hp["weight_decay"][i],
                )
            )
    for x, y in _batches(1):
        for i, (m, opt) in enumerate(zip(models, opts)):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(m(x[i]), y[i]).backward()
            opt.step()
    return [[p.detach().clone() for p in m.parameters()] for m in models]


def _stacked(lrs: list[float], hp: dict, family: str) -> list[list[torch.Tensor]]:
    """Train the same K models as a single stacked tensor."""
    models = _models(0)
    n_params = len(list(models[0].parameters()))
    stacked = [
        torch.nn.Parameter(torch.stack([list(m.parameters())[j] for m in models]))
        for j in range(n_params)
    ]
    device, dtype = stacked[0].device, stacked[0].dtype

    def vec(values: list[float]) -> torch.Tensor:
        return per_submodel_tensor(values, device, dtype)

    opt: torch.optim.Optimizer
    if family == "sgd":
        opt = StackedSGD(
            stacked,
            lr=vec(lrs),
            momentum=vec(hp["momentum"]),
            weight_decay=vec(hp["weight_decay"]),
        )
    else:
        opt = StackedAdam(
            stacked,
            lr=vec(lrs),
            beta1=vec(hp["beta1"]),
            beta2=vec(hp["beta2"]),
            eps=vec(hp["eps"]),
            weight_decay=vec(hp["weight_decay"]),
            decoupled=True,
        )

    for x, y in _batches(1):
        opt.zero_grad(set_to_none=True)
        # Batched equivalent of the separate models' forward pass.
        hidden = torch.baddbmm(stacked[1].unsqueeze(1), x, stacked[0].transpose(1, 2))
        hidden = torch.tanh(hidden)
        out = torch.baddbmm(stacked[3].unsqueeze(1), hidden, stacked[2].transpose(1, 2))
        # Sum of the K losses: each sub-model's gradient stays confined to its
        # own slice of the stacked tensor.
        loss = torch.stack(
            [torch.nn.functional.mse_loss(out[i], y[i]) for i in range(K)]
        ).sum()
        loss.backward()
        opt.step()
    return [[stacked[j][i].detach().clone() for j in range(n_params)] for i in range(K)]


def compare(name: str, lrs: list[float], hp: dict, family: str) -> bool:
    reference = _reference(lrs, hp, family)
    stacked = _stacked(lrs, hp, family)
    worst = 0.0
    for i in range(K):
        for a, b in zip(reference[i], stacked[i]):
            worst = max(worst, (a - b).abs().max().item())
    ok = worst < 1e-5
    print(f"  {name:44s} max|diff| = {worst:.3e}  {'ok' if ok else '<<< FAILS'}")
    return ok


def amp_case() -> bool:
    """Same comparison under autocast + GradScaler, on the GPU.

    This is the risky part of the sliced design. ``GradScaler.unscale_`` walks
    ``optimizer.param_groups`` to divide the gradients back down, so the outer
    optimizer has to expose the *stacked* tensors -- the views own no storage
    of their own. If it exposed the views instead, their ``.grad`` would still
    be unset at unscale time, the gradients would stay multiplied by the scale
    factor, and training would silently diverge.
    """
    torch.set_default_dtype(torch.float32)
    dev = torch.device("cuda")
    lrs = [1e-3, 5e-3, 1e-2, 3e-2]
    hp = {
        "beta1": [0.9] * K,
        "beta2": [0.999] * K,
        "eps": [1e-8] * K,
        "weight_decay": [1e-2] * K,
    }

    def run_reference() -> list[list[torch.Tensor]]:
        models = [m.to(dev) for m in _models(0)]
        opts = [
            torch.optim.AdamW(
                m.parameters(),
                lr=lrs[i],
                betas=(hp["beta1"][i], hp["beta2"][i]),
                eps=hp["eps"][i],
                weight_decay=hp["weight_decay"][i],
            )
            for i, m in enumerate(models)
        ]
        scalers = [torch.amp.GradScaler("cuda") for _ in models]
        for x, y in _batches(1):
            x, y = x.to(dev), y.to(dev)
            for i, (m, opt, sc) in enumerate(zip(models, opts, scalers)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = torch.nn.functional.mse_loss(m(x[i]), y[i])
                sc.scale(loss).backward()
                sc.step(opt)
                sc.update()
        return [[p.detach().float().clone() for p in m.parameters()] for m in models]

    def run_stacked() -> list[list[torch.Tensor]]:
        models = [m.to(dev) for m in _models(0)]
        n_params = len(list(models[0].parameters()))
        stacked = [
            torch.nn.Parameter(
                torch.stack([list(m.parameters())[j] for m in models]).contiguous()
            )
            for j in range(n_params)
        ]
        dtype = stacked[0].dtype

        def vec(values: list[float]) -> torch.Tensor:
            return per_submodel_tensor(values, dev, dtype)

        opt = StackedAdam(
            stacked,
            lr=vec(lrs),
            beta1=vec(hp["beta1"]),
            beta2=vec(hp["beta2"]),
            eps=vec(hp["eps"]),
            weight_decay=vec(hp["weight_decay"]),
            decoupled=True,
        )
        scaler = torch.amp.GradScaler("cuda")
        for x, y in _batches(1):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = torch.baddbmm(
                    stacked[1].unsqueeze(1), x, stacked[0].transpose(1, 2)
                )
                hidden = torch.tanh(hidden)
                out = torch.baddbmm(
                    stacked[3].unsqueeze(1), hidden, stacked[2].transpose(1, 2)
                )
                loss = torch.stack(
                    [torch.nn.functional.mse_loss(out[i], y[i]) for i in range(K)]
                ).sum()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        return [
            [stacked[j][i].detach().float().clone() for j in range(n_params)]
            for i in range(K)
        ]

    reference, stacked_out = run_reference(), run_stacked()
    worst = 0.0
    for i in range(K):
        for a, b in zip(reference[i], stacked_out[i]):
            worst = max(worst, (a - b).abs().max().item())
    # fp16 forward, so the bar is looser than the float64 cases. A missing
    # unscale would show up as a gap of order the scale factor, not 1e-3.
    ok = worst < 1e-2
    print(
        f"  {'AMP + GradScaler (cuda)':44s} max|diff| = {worst:.3e}  {'ok' if ok else '<<< FAILS'}"
    )
    return ok


def main() -> int:
    # float64 isolates numerical error from algorithmic error.
    torch.set_default_dtype(torch.float64)
    results = []

    lrs_varied = [1e-3, 5e-3, 1e-2, 3e-2]
    lrs_equal = [1e-2] * K

    sgd_plain = {"momentum": [0.0] * K, "weight_decay": [0.0] * K}
    sgd_varied = {
        "momentum": [0.0, 0.5, 0.9, 0.95],
        "weight_decay": [0.0, 1e-4, 1e-3, 1e-2],
    }
    adam_plain = {
        "beta1": [0.9] * K,
        "beta2": [0.999] * K,
        "eps": [1e-8] * K,
        "weight_decay": [1e-2] * K,
    }
    adam_varied = {
        "beta1": [0.8, 0.85, 0.9, 0.95],
        "beta2": [0.99, 0.995, 0.999, 0.9999],
        "eps": [1e-8, 1e-7, 1e-6, 1e-5],
        "weight_decay": [0.0, 1e-3, 1e-2, 5e-2],
    }

    print("SGD")
    results.append(compare("varied lr", lrs_varied, sgd_plain, "sgd"))
    results.append(compare("equal lr (current path)", lrs_equal, sgd_plain, "sgd"))
    results.append(compare("varied lr + momentum + wd", lrs_varied, sgd_varied, "sgd"))

    print("AdamW")
    results.append(compare("varied lr", lrs_varied, adam_plain, "adamw"))
    results.append(compare("equal lr (current path)", lrs_equal, adam_plain, "adamw"))
    results.append(
        compare("every hyperparameter varied", lrs_varied, adam_varied, "adamw")
    )

    if torch.cuda.is_available():
        print("AMP")
        results.append(amp_case())
    else:
        print("AMP: skipped (no GPU) -- run this on the VM before a campaign")

    print()
    if all(results):
        print(f"ALL OK ({len(results)}/{len(results)})")
        return 0
    print(f"{results.count(False)} of {len(results)} FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
