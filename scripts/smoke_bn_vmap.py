#!/usr/bin/env python3
"""Diagnóstico: ¿se actualizan las running stats de BatchNorm bajo vmap?

Contexto. Los resultados de `unifiednn` daban accuracy de azar en 13 de 15
experimentos. La causa identificada por lectura de código es que
``_native_bn`` casteaba ``running_mean``/``running_var`` al dtype de la
entrada; bajo AMP eso produce copias y la actualización in-place de
``torch.native_batch_norm`` se pierde, dejando las running stats congeladas en
(0, 1). El entrenamiento no se ve afectado —BN usa estadísticas del batch en
modo train— pero todo forward en modo eval normaliza mal y colapsa a azar.

Este script ejercita el camino real (``MultiModel`` con vmap) y responde:

  1. Con el fix aplicado, ¿se mueven las running stats bajo AMP?
  2. ¿Existe un segundo defecto independiente del dtype, por el que las
     escrituras in-place no se propaguen a los buffers apilados por
     ``stack_module_state``?  Se prueba corriendo también sin AMP.

Uso (en la VM, con GPU):
    python scripts/smoke_bn_vmap.py
"""

from __future__ import annotations

import sys

import torch
from torch import nn

from core.unifiednn import MultiModel


class TinyCNN(nn.Module):
    """Mínimo con BatchNorm2d, que es la capa afectada."""

    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.head = nn.Linear(8, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        return self.head(h.mean(dim=(-2, -1)))


def buffer_state(multi: MultiModel) -> dict[str, tuple[float, float]]:
    """Devuelve (media, varianza-media) de cada buffer apilado registrado."""
    out = {}
    for name, buf in multi.named_buffers():
        if "running" in name:
            out[name] = (float(buf.float().mean()), float(buf.float().std()))
    return out


def run_case(amp: bool, steps: int = 12) -> bool:
    device = torch.device("cuda")
    torch.manual_seed(0)
    models = [TinyCNN().to(device) for _ in range(2)]
    multi = MultiModel(models, task="classification", use_vmap=True).to(device)
    multi.train()

    assert multi._use_vmap, "el test necesita la rama vmap (K>1)"

    before = buffer_state(multi)
    opt = torch.optim.SGD(multi.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda") if amp else None

    for _ in range(steps):
        x = torch.randn(2, 8, 3, 16, 16, device=device) * 3.0 + 1.0
        y = torch.randint(0, 4, (2, 8), device=device)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast("cuda"):
                yp = multi.forward_per_sub(x)
                loss = nn.functional.cross_entropy(
                    yp.reshape(-1, yp.shape[-1]), y.reshape(-1)
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            yp = multi.forward_per_sub(x)
            loss = nn.functional.cross_entropy(
                yp.reshape(-1, yp.shape[-1]), y.reshape(-1)
            )
            loss.backward()
            opt.step()

    after = buffer_state(multi)

    label = "AMP ON " if amp else "AMP OFF"
    moved = False
    print(f"\n=== {label} (K=2, vmap, {steps} pasos) ===")
    for k in sorted(before):
        b, a = before[k], after[k]
        delta = abs(a[0] - b[0]) + abs(a[1] - b[1])
        ok = delta > 1e-6
        moved = moved or ok
        print(
            f"  {'OK ' if ok else 'SIN CAMBIO'}  {k}: "
            f"media {b[0]:+.4f} -> {a[0]:+.4f} | std {b[1]:.4f} -> {a[1]:.4f}"
        )
    print(f"  => running stats {'SE ACTUALIZAN' if moved else 'CONGELADAS'}")
    return moved


def main() -> int:
    if not torch.cuda.is_available():
        print("ERROR: se necesita GPU (este test corre en la VM)")
        return 2
    print(
        f"torch {torch.__version__} | cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}"
    )

    amp_ok = run_case(amp=True)
    noamp_ok = run_case(amp=False)

    print("\n================ VEREDICTO ================")
    if amp_ok and noamp_ok:
        print("El fix del cast resuelve el problema. Un solo defecto, ya corregido.")
        return 0
    if noamp_ok and not amp_ok:
        print("El fix del cast NO alcanza bajo AMP. Queda un defecto adicional en")
        print("la ruta autocast; revisar el forward vmapeado.")
        return 1
    print("Las running stats no se actualizan ni siquiera sin AMP: existe el")
    print("segundo defecto sospechado — las escrituras in-place no se propagan")
    print("a los buffers apilados por stack_module_state. El fix del cast es")
    print("necesario pero no suficiente.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
