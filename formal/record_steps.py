"""Record what one step of the unified model's optimizer runs, and write it as Lean.

The proofs in ``UnifiedModel/Optimizer.lean`` are about the definitions in
``UnifiedModel/Generated.lean``, and those are not written by hand: this script
builds the optimizer through the executor's own ``_build_bucket_optimizer``,
runs a real ``step()``, and records every ATen operation PyTorch dispatches.

    python formal/record_steps.py            # write Generated.lean
    python formal/record_steps.py --check    # fail if it is out of date

How an operation becomes a formula:

* ``FORMULAS`` gives each one its documented meaning. Every operation in it is
  elementwise, so one coordinate stands for all of them. Anything that is not in
  the table stops the script.
* An in-place operation gives its tensor a new name, so nothing is overwritten.
* A constant becomes the hyperparameter expression with that value. The values
  below are chosen so that no two expressions coincide; a constant that matches
  none, or more than one, stops the script.

Before anything is written, the text of every formula is evaluated with the
recorded numbers and compared against what the step left in memory, so a wrong
entry in the table does not survive.

What this does not see: the CUDA ``fused`` kernels, which do the whole step in a
single operation, and rounding, because the proofs are about real numbers.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fugue.core.executors.unified import MultiModel, _build_bucket_optimizer
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec

OUT = Path(__file__).parent / "UnifiedModel" / "Generated.lean"
K = 2
STEP = 4  # the step that is recorded; `t` in the formulas

# {0}, {1}, {2} are the operands, {a} the scalar argument.
FORMULAS = {
    "aten.add.Tensor": "{0} + {a} * {1}",
    "aten.add_.Tensor": "{0} + {a} * {1}",
    "aten.add_.Scalar": "{0} + {a}",
    "aten.mul_.Tensor": "{0} * {a}",
    "aten.div.Tensor": "{0} / {a}",
    "aten.sqrt.default": "sqrt ({0})",
    "aten.lerp_.Scalar": "{0} + {a} * ({1} - {0})",
    "aten.addcmul_.default": "{0} + {a} * {1} * {2}",
    "aten.addcdiv_.default": "{0} + {a} * {1} / {2}",
    "aten.clone.default": "{0}",
    "aten.detach.default": "{0}",
}
# Bookkeeping: slicing the stacked gradient into rows, the profiler's marks, and
# reading the step counter.
IGNORED = ("profiler.", "aten.unbind.int", "aten._local_scalar_dense")

HYPERPARAMETERS = {
    "sgd": ("lr", "mu", "wd"),
    "adam": ("lr", "beta1", "beta2", "eps", "wd"),
    "adamw": ("lr", "beta1", "beta2", "eps", "wd"),
}
VALUES = {
    "lr": (0.1, 0.23),
    "mu": (0.91, 0.87),
    "wd": (0.013, 0.017),
    "beta1": (0.9, 0.82),
    "beta2": (0.999, 0.97),
    "eps": (1e-8, 1e-6),
}
STATE = {
    "sgd": (("momentum_buffer", "buf"),),
    "adam": (("exp_avg", "m"), ("exp_avg_sq", "v")),
    "adamw": (("exp_avg", "m"), ("exp_avg_sq", "v")),
}


def expressions(kind: str, lr: str, i: str) -> list[str]:
    """The scalars a step of ``kind`` may use, for the member with suffix ``i``."""
    if kind == "sgd":
        return [f"-{lr}", f"mu{i}", f"wd{i}"]
    bias1, bias2 = f"(1 - beta1{i} ^ t)", f"(1 - beta2{i} ^ t)"
    shared = [
        f"(1 - beta1{i})",
        f"beta2{i}",
        f"(1 - beta2{i})",
        f"eps{i}",
        f"(sqrt {bias2})",
        f"-({lr} / {bias1})",
    ]
    decay = f"(1 - {lr} * wd{i})" if kind == "adamw" else f"wd{i}"
    return [*shared, decay]


def evaluate(text: str, env: dict[str, Any]) -> Any:
    """Read a formula the way Lean does: only the power sign differs in Python."""
    return eval(text.replace("^", "**"), {"__builtins__": {}}, env)


def root(x: Any) -> Any:
    return x.sqrt() if isinstance(x, torch.Tensor) else math.sqrt(x)


class Recorder(TorchDispatchMode):
    """Writes down every operation as ``name := formula`` while it runs."""

    def __init__(
        self, names: dict[int, str], constants: dict[str, float], shape: torch.Size
    ) -> None:
        super().__init__()
        self.names = dict(names)
        self.constants = constants
        self.shape = shape
        self.lines: list[tuple[str, str]] = []
        self._alive: list[torch.Tensor] = []  # a freed address could be reused

    def constant(self, value: float) -> str:
        found = [
            text
            for text, known in self.constants.items()
            if math.isclose(value, known, rel_tol=1e-14, abs_tol=0.0)
        ]
        if len(found) != 1:
            raise SystemExit(f"constant {value!r} matches {found or 'nothing'}")
        return found[0]

    def operand(self, x: torch.Tensor) -> str:
        if x.shape != self.shape:
            raise SystemExit(f"operand of shape {tuple(x.shape)}, not {self.shape}")
        return self.names[x.data_ptr()]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kwargs = kwargs or {}
        op = str(func)
        counter = isinstance(args[0], torch.Tensor) and args[0].ndim == 0
        if op.startswith(IGNORED) or counter:
            return func(*args, **kwargs)
        if op not in FORMULAS:
            raise SystemExit(f"no formula for {op}")

        tensors = [self.operand(a) for a in args if isinstance(a, torch.Tensor)]
        scalars = [a for a in args if not isinstance(a, torch.Tensor)]
        scalars += [kwargs[k] for k in ("alpha", "value") if k in kwargs]
        formula = FORMULAS[op]
        if op.startswith("aten.add") and len(tensors) == 1:
            formula = FORMULAS["aten.add_.Scalar"]
        elif op.startswith("aten.add.") or op == "aten.add_.Tensor":
            scalars = scalars or [1.0]
        if len(scalars) != ("{a}" in formula):
            raise SystemExit(f"{op} called with scalars {scalars}")
        a = self.constant(float(scalars[0])) if scalars else ""

        result = func(*args, **kwargs)
        name = f"x{len(self.lines) + 1}"
        self.lines.append((name, formula.format(*tensors, a=a)))
        self.names[result.data_ptr()] = name
        self._alive.append(result)
        return result


def job(kind: str, i: int, values: Mapping[str, tuple[float, ...]]) -> JobSpec:
    v = {name: pair[i] for name, pair in values.items()}
    kwargs: dict[str, Any] = {"weight_decay": v["wd"]}
    if kind == "sgd":
        kwargs["momentum"] = v["mu"]
    else:
        kwargs |= {"betas": (v["beta1"], v["beta2"]), "eps": v["eps"]}
    return JobSpec(
        job_id=f"j{i}",
        exp_id="E01",
        dataset="cifar10",
        model="mlp",
        batch_size=8,
        epochs=5,
        lr=v["lr"],
        amp=False,
        optimizer=kind,
        optimizer_kwargs=tuple(kwargs.items()),
        split=SplitSpec(kind="fixed"),
    )


def record(
    name: str,
    doc: str,
    kind: str,
    *,
    shared: bool = False,
    frozen: bool = False,
    first: bool = False,
    zero: tuple[str, ...] = (),
) -> str:
    """One recorded step as a Lean definition.

    ``shared``: the members agree on every hyperparameter, so the bucket gets one
    plain optimizer over the stacked tensor. Otherwise each member is a
    param_group of its own. ``frozen``: member 0 has been through ``freeze_sub``.
    ``zero``: hyperparameters set to zero, for which PyTorch skips operations.
    """
    values = {
        h: (0.0, 0.0) if h in zero else (VALUES[h][0],) * 2 if shared else VALUES[h]
        for h in HYPERPARAMETERS[kind]
    }
    nets: list[torch.nn.Module] = [
        torch.nn.Linear(3, 2, bias=False).double() for _ in range(K)
    ]
    multi = MultiModel(nets, task="regression")
    optimizer = _build_bucket_optimizer(
        [job(kind, i, values) for i in range(K)], multi, torch.device("cpu")
    )
    (stacked,) = multi._vparams.values()
    inner = optimizer if shared else optimizer._inner  # type: ignore[attr-defined]
    for _ in range(0 if first else STEP - 1):
        stacked.grad = torch.randn_like(stacked)
        optimizer.step()
    if frozen:
        optimizer.freeze_sub(0)  # type: ignore[attr-defined]
    stacked.grad = torch.randn_like(stacked)

    # The tensors a step may read: the whole stack, or one row per member.
    suffixes = [""] if shared else [f"_{i}" for i in range(K)]
    params = [stacked] if shared else [views[0] for views in optimizer._views]  # type: ignore[attr-defined]
    grads = [stacked.grad] if shared else list(stacked.grad.unbind(0))
    names: dict[int, str] = {}
    numbers: dict[str, Any] = {"sqrt": root, "t": 1 if first else STEP}
    constants = {"0": 0.0, "1": 1.0}
    tensors_in: list[str] = []
    for i, (s, param, grad) in enumerate(zip(suffixes, params, grads)):
        held = {f"p{s}": param, f"g{s}": grad}
        for key, short in STATE[kind]:
            tensor = inner.state[param].get(key)
            if tensor is not None:
                held[f"{short}{s}"] = tensor
        for text, tensor in held.items():
            names[tensor.data_ptr()] = text
            numbers[text] = tensor.detach().clone()
            tensors_in.append(text)
        numbers |= {f"{h}{s}": values[h][i] for h in values}
        lr = "0" if frozen and i == 0 else f"lr{s}"
        for text in expressions(kind, lr, s):
            value = float(evaluate(text, numbers))
            if value not in (0.0, 1.0):
                constants[text] = value

    with Recorder(names, constants, params[0].shape) as recorder:
        optimizer.step()

    outputs = []
    for param in params:
        after = [param, *(inner.state[param].get(key) for key, _ in STATE[kind])]
        held_after = [x for x in after if x is not None]
        outputs.append([(recorder.names[x.data_ptr()], x) for x in held_after])

    # The check on the table: the same text, with the recorded numbers.
    for line, formula in recorder.lines:
        numbers[line] = evaluate(formula, numbers)
    for text, actual in itertools.chain.from_iterable(outputs):
        torch.testing.assert_close(numbers[text], actual.detach(), rtol=1e-12, atol=0)

    scalars = " ".join(f"{h}{s}" for s in suffixes for h in values if h not in zero)
    rows = [", ".join(text for text, _ in row) for row in outputs]
    kinds = [" × ".join(["ℝ"] * len(row)) for row in outputs]
    wrap = len(rows) > 1
    result = ", ".join(f"({r})" if wrap else r for r in rows)
    returns = " × ".join(f"({k})" if wrap else k for k in kinds)
    time = "(t : ℕ) " if kind != "sgd" else ""
    body = "\n".join(f"  let {line} := {formula}" for line, formula in recorder.lines)
    return (
        f"/-- {doc} -/\n"
        f"def {name} {time}({scalars} : ℝ) ({' '.join(tensors_in)} : ℝ) :\n"
        f"    {returns} :=\n{body}\n  ({result})\n"
    )


def generate() -> str:
    torch.manual_seed(0)
    blocks = []
    for kind, title in (("sgd", "SGD"), ("adam", "Adam"), ("adamw", "AdamW")):
        blocks += [
            record(
                f"{kind}Members",
                f"{title}, one param_group per member: their hyperparameters differ.",
                kind,
            ),
            record(
                f"{kind}Frozen",
                f"{title} after `freeze_sub(0)`.",
                kind,
                frozen=True,
            ),
            record(
                f"{kind}Shared",
                f"{title}, one param_group over the stacked tensor: the members agree on "
                "every\nhyperparameter. One coordinate of the stack, whichever member it "
                "belongs to.",
                kind,
                shared=True,
            ),
            record(
                f"{kind}NoDecay",
                f"{title} with zero weight decay, for which PyTorch may skip operations.",
                kind,
                zero=("wd",),
            ),
        ]
    blocks += [
        record(
            "sgdNoMomentum",
            "SGD with zero momentum: there is no velocity buffer.",
            "sgd",
            zero=("mu",),
        ),
        record(
            "sgdPlain",
            "SGD with neither momentum nor weight decay.",
            "sgd",
            zero=("mu", "wd"),
        ),
        record(
            "sgdFirst",
            "The first step of SGD with momentum, which creates the buffer.",
            "sgd",
            first=True,
        ),
    ]
    header = (
        "/-\n"
        "GENERATED by formal/record_steps.py from recorded optimizer steps. Do not edit:\n"
        "run the script again, with --check to see whether this file is out of date.\n"
        "-/\n"
        "module\n\n"
        "public import Mathlib.Analysis.Real.Sqrt\n\n"
        "set_option linter.unusedVariables false\n\n"
        "@[expose] public noncomputable section\n\n"
        "namespace UnifiedModel.Generated\n\n"
        "open Real (sqrt)\n\n"
    )
    return header + "\n".join(blocks) + "\nend UnifiedModel.Generated\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    text = generate()
    if not parser.parse_args().check:
        OUT.write_text(text, encoding="utf-8")
    elif OUT.read_text(encoding="utf-8") != text:
        sys.exit(f"{OUT} is out of date: run python formal/record_steps.py")


if __name__ == "__main__":
    main()
