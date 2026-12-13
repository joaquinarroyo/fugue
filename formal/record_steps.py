"""Record the optimizer step of a real training run, and write it as Lean.

The proofs in ``UnifiedModel/Optimizer.lean`` are about the definitions in
``UnifiedModel/Generated.lean``, and those are not written by hand.

    python formal/record_steps.py            # write Generated.lean
    python formal/record_steps.py --check    # fail if it is out of date

Two members are trained through ``UnifiedTrainer.run``, by the same harness the tests
use (``tests/unified_run.py``), and one ``step()`` of that run is recorded:

* **What fugue asks for.** On a GPU the step is one call per param_group to a fused
  kernel: ``_fused_sgd_``, ``_fused_adam_`` or ``_fused_adamw_``. PyTorch has the same
  calls on the CPU, so the run makes them without a GPU. Each call's tensors are
  matched to a member by address and its scalars to a hyperparameter by value; one
  that matches none, or more than one, stops the script. So does any other operation.
* **What the kernel does.** ``cuda_kernel.py`` reads it from the source of the CUDA
  kernel. It is elementwise, so one coordinate stands for all of them.

Before anything is written, the text of every formula is evaluated with the recorded
numbers and compared against what the step left in memory.

What this does not see is rounding, because the proofs are about real numbers, and the
execution on a GPU: the formulas are read from the kernel's source, not from its run.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parent.parent
# `src/` first: an editable install may point at another checkout.
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(Path(__file__).resolve().parent)]

from cuda_kernel import KERNELS, formulas  # noqa: E402

from fugue.helpers.stacked_optim import _SlicedStacked  # noqa: E402
from tests.unified_run import job, train_unified  # noqa: E402

OUT = Path(__file__).parent / "UnifiedModel" / "Generated.lean"
K = 2
#: The step that is recorded, ``t`` in the formulas. An epoch of the harness has six,
#: so by the eighth a member with a budget of one epoch has been frozen.
STEP = 8

# Slicing the stacked gradient into rows and the profiler's marks.
IGNORED = ("profiler.", "aten.unbind.int")

# Chosen so that no two coincide.
VALUES = {
    "lr": (0.011, 0.023),
    "mu": (0.91, 0.87),
    "wd": (0.013, 0.017),
    "beta1": (0.9, 0.82),
    "beta2": (0.999, 0.97),
    "eps": (1e-8, 1e-6),
}
HYPERPARAMETERS = {
    "sgd": ("lr", "mu", "wd"),
    "adam": ("lr", "beta1", "beta2", "eps", "wd"),
    "adamw": ("lr", "beta1", "beta2", "eps", "wd"),
}
#: The state a step keeps per coordinate: PyTorch's key, the short name, the kernel's.
STATE = {
    "sgd": (("momentum_buffer", "buf", "kMomentumBufferIdx"),),
    "adam": (("exp_avg", "m", "kExpAvgIdx"), ("exp_avg_sq", "v", "kExpAvgSqIdx")),
}
STATE["adamw"] = STATE["adam"]


def evaluate(text: str, numbers: dict[str, Any]) -> Any:
    """Read a formula the way Lean does: only the power sign differs in Python."""
    return eval(text.replace("^", "**"), {"__builtins__": {}}, numbers)


def root(x: Any) -> Any:
    return x.sqrt() if isinstance(x, torch.Tensor) else math.sqrt(x)


class Recorder(TorchDispatchMode):
    """Writes down every kernel call of a step as ``name := formula`` lines."""

    def __init__(
        self,
        names: dict[int, tuple[str, tuple[int, int]]],
        hyperparameters: dict[str, float],
    ) -> None:
        super().__init__()
        self.names = dict(names)
        self.hyperparameters = hyperparameters
        self.lines: list[tuple[str, str]] = []

    def symbol(self, value: float) -> str:
        if value in (0.0, 1.0):
            return str(int(value))
        # Not ==: the stacked optimizer keeps them in the default dtype, float32 under AMP.
        found = [
            h
            for h, known in self.hyperparameters.items()
            if math.isclose(known, value, rel_tol=1e-6)
        ]
        if len(found) != 1:
            raise SystemExit(f"constant {value!r} matches {found or 'nothing'}")
        return found[0]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kwargs = kwargs or {}
        operation = str(func)
        counters = isinstance(args[0], (list, tuple)) and all(
            isinstance(x, torch.Tensor) and x.ndim == 0 for x in args[0]
        )
        if operation.startswith(IGNORED) or counters:
            return func(*args, **kwargs)
        if operation not in KERNELS:
            raise SystemExit(f"the step runs {operation}, which is not a fused kernel")
        self._kernel(operation, [list(a) for a in args], dict(kwargs))
        return func(*args, **kwargs)

    def _kernel(
        self, operation: str, lists: list[list[torch.Tensor]], kwargs: dict[str, Any]
    ) -> None:
        params, grads, *state = lists
        symbols: dict[str, str] = {}
        if operation != "aten._fused_sgd_.default":
            *state, largest, steps = state
            if largest or any(s.item() != STEP for s in steps):
                raise SystemExit("AMSGrad, or a step count that is not the step")
            symbols["step_count"] = "t"
        held = [params, grads, *(s for s in state if s)]
        kept = STATE["sgd" if operation == "aten._fused_sgd_.default" else "adam"]
        names = ["kParamIdx", "kGradIdx", *(slot for _, _, slot in kept)][: len(held)]

        facts: dict[str, Any] = {
            "grad_scale_ptr": False,
            "amsgrad": False,
            "nesterov": False,
        }
        for key, value in kwargs.items():
            if isinstance(value, bool):
                facts[key] = value
            elif key == "grad_scale":
                if value is not None:
                    facts["grad_scale_ptr"] = True
                    symbols["grad_scale_ptr"] = "scale"
            elif key != "found_inf":  # nothing overflowed: the kernel goes on
                facts[key] = value
                symbols[key] = self.symbol(value)

        # Position j of every list has to be the same tensor of the same member.
        # The first one is written down; the kernel does the same to the others.
        for j in range(len(params)):
            if len({self.names[x[j].data_ptr()][1] for x in held}) != 1:
                raise SystemExit("the lists of a call do not line up")
        if self.names[params[0].data_ptr()][1][1] != 0:
            raise SystemExit("the first tensor is not the first parameter")
        coordinate = {
            slot: self.names[x[0].data_ptr()][0] for slot, x in zip(names, held)
        }
        lines, after = formulas(
            operation, facts, symbols, coordinate, len(self.lines) + 1
        )
        self.lines += [(name, text.replace("**", "^")) for name, text in lines]
        for slot, x in zip(names, held):
            address = x[0].data_ptr()
            self.names[address] = (after[slot], self.names[address][1])


def record(
    name: str,
    doc: str,
    kind: str,
    *,
    shared: bool = False,
    frozen: bool = False,
    scaled: bool = False,
    zero: tuple[str, ...] = (),
) -> str:
    """One recorded step as a Lean definition.

    ``shared``: the members agree on every hyperparameter, so the bucket gets one
    param_group over the stacked tensors. Otherwise each member has its own.
    ``frozen``: member 0's budget ended an epoch before. ``scaled``: the gradients
    arrive multiplied by AMP's loss scale. ``zero``: hyperparameters set to zero, for
    which the kernel skips operations.
    """
    values = {
        h: (0.0, 0.0) if h in zero else (VALUES[h][0],) * 2 if shared else VALUES[h]
        for h in HYPERPARAMETERS[kind]
    }
    jobs = []
    for i in range(K):
        v = {h: pair[i] for h, pair in values.items()}
        extra: dict[str, Any] = {"weight_decay": v["wd"]}
        if kind == "sgd":
            extra["momentum"] = v["mu"]
        else:
            extra |= {"betas": (v["beta1"], v["beta2"]), "eps": v["eps"]}
        epochs = 1 if frozen and i == 0 else 2
        jobs.append(job(i, kind, lr=v["lr"], epochs=epochs, amp=scaled, **extra))

    recorded: list[str] = []

    def watch(bucket: Any) -> None:
        optimizer = bucket.opt_fused
        if isinstance(optimizer, _SlicedStacked) == shared:
            raise SystemExit("the bucket did not take the expected optimizer path")
        step = optimizer.step
        calls = 0

        def observed(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls != STEP:
                return step(*args, **kwargs)
            recorded.append(one_step(bucket, lambda: step(*args, **kwargs)))
            return None

        optimizer.step = observed

    def one_step(bucket: Any, step: Callable[[], Any]) -> str:
        optimizer = bucket.opt_fused
        stacked = list(bucket.multi._vparams.values())
        scale = float(optimizer.grad_scale) if scaled else 1.0  # GradScaler sets it

        # The tensors a step may touch: the whole stacks, or one row per member.
        suffixes = [""] if shared else [f"_{i}" for i in range(K)]
        names: dict[int, tuple[str, tuple[int, int]]] = {}
        numbers: dict[str, Any] = {"sqrt": root, "t": STEP, "scale": scale}
        inputs: list[str] = []
        kept: list[list[torch.Tensor]] = []
        for i, s in enumerate(suffixes):
            rows = stacked if shared else optimizer._views[i]
            holder = optimizer if shared else optimizer._inner
            for j, (whole, row) in enumerate(zip(stacked, rows)):
                held = {"p": row, "g": whole.grad if shared else whole.grad[i]}
                for key, short, _ in STATE[kind]:
                    if holder.state[row].get(key) is not None:
                        held[short] = holder.state[row][key]
                for short, tensor in held.items():
                    names[tensor.data_ptr()] = (short + s, (i, j))
                    if j == 0:
                        numbers[short + s] = tensor.detach().clone()
                        inputs.append(short + s)
                if j == 0:
                    kept.append([x for short, x in held.items() if short != "g"])
            numbers |= {f"{h}{s}": values[h][i] for h in values}

        known = {
            f"{h}{s}": values[h][i] for i, s in enumerate(suffixes) for h in values
        }
        with Recorder(names, {h: v for h, v in known.items() if v}) as recorder:
            step()

        # Under AMP the parameters are float32, as they are on a GPU.
        rtol, atol = (1e-4, 1e-7) if scaled else (1e-11, 1e-15)
        for line, formula in recorder.lines:
            numbers[line] = evaluate(formula, numbers)
        rows_out = [[recorder.names[x.data_ptr()][0] for x in row] for row in kept]
        for row, tensors in zip(rows_out, kept):
            for text, actual in zip(row, tensors):
                torch.testing.assert_close(
                    numbers[text], actual.detach(), rtol=rtol, atol=atol
                )
        return lean(name, doc, kind, recorder.lines, suffixes, inputs, rows_out)

    def lean(
        name: str,
        doc: str,
        kind: str,
        lines: list[tuple[str, str]],
        suffixes: list[str],
        inputs: list[str],
        rows: list[list[str]],
    ) -> str:
        scalars = [f"{h}{s}" for s in suffixes for h in values if h not in zero]
        scalars += ["scale"] if scaled else []
        wrap = len(rows) > 1
        outputs = [", ".join(row) for row in rows]
        kinds = [" × ".join(["ℝ"] * len(row)) for row in rows]
        result = ", ".join(f"({r})" if wrap else r for r in outputs)
        returns = " × ".join(f"({k})" if wrap else k for k in kinds)
        time = "(t : ℕ) " if kind != "sgd" else ""
        body = "\n".join(
            f"  let {line} := {text.replace('sqrt(', 'sqrt (')}" for line, text in lines
        )
        return (
            f"/-- {doc} -/\n"
            f"def {name} {time}({' '.join(scalars)} : ℝ) ({' '.join(inputs)} : ℝ) :\n"
            f"    {returns} :=\n{body}\n  ({result})\n"
        )

    train_unified(jobs, on_bucket=watch)
    if len(recorded) != 1:
        raise SystemExit(f"{name}: step {STEP} was recorded {len(recorded)} times")
    return recorded[0]


def generate() -> str:
    blocks = []
    for kind, title in (("sgd", "SGD"), ("adam", "Adam"), ("adamw", "AdamW")):
        blocks += [
            record(
                f"{kind}Members",
                f"{title}, one param_group per member: their hyperparameters differ.",
                kind,
            ),
            record(
                f"{kind}Scaled",
                f"{title} under mixed precision: the gradients arrive multiplied by "
                "`scale`.",
                kind,
                scaled=True,
            ),
            record(
                f"{kind}Frozen",
                f"{title} once member 0 has used up its epochs.",
                kind,
                frozen=True,
            ),
            record(
                f"{kind}Shared",
                f"{title}, one param_group over the stacked tensors: the members agree "
                "on every\nhyperparameter. One coordinate of the stack, whichever "
                "member it belongs to.",
                kind,
                shared=True,
            ),
            record(
                f"{kind}NoDecay",
                f"{title} with zero weight decay, for which the kernel skips a term.",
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
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    check = parser.parse_args().check
    text = generate()
    if not check:
        OUT.write_text(text, encoding="utf-8")
    elif OUT.read_text(encoding="utf-8") != text:
        sys.exit(f"{OUT} is out of date: run python formal/record_steps.py")


if __name__ == "__main__":
    main()
