"""Read what PyTorch's fused CUDA kernels do to one coordinate, from their source.

On a GPU the whole optimizer step is one operation, so there is nothing to record
inside it. What it computes is in the C++ of the PyTorch release fugue pins: a short
function, ``sgd_math`` or ``adam_math``, applied to each coordinate. This module
downloads that file, checks it is the one that was read, and runs the body of the
function on names instead of numbers.

Only what those two functions use is understood: assignments, ``if``/``else`` on values
known at the call, arithmetic, ``fma``, ``sqrt`` and ``pow``. Anything else raises, and
so does reading or writing a coordinate other than the one at hand.
"""

from __future__ import annotations

import ast
import hashlib
import re
import urllib.request
from functools import cache
from typing import Any

import torch

VERSION = "2.11.0"
_URL = (
    "https://raw.githubusercontent.com/pytorch/pytorch/v{}/aten/src/ATen/native/cuda/{}"
)
_FILES = {
    "fused_adam_utils.cuh": "e1961b2ebdaf8157707bc79de5b2a83a1a2ec18afc0ce91be32447066dbae5b7",
    "FusedSgdKernel.cu": "1927b19364fa4cbb5e6b063e5e2f32d5f77512b4560425e6344165e692465f9e",
}
#: operation -> (file, function, the mode its template is instantiated with).
KERNELS = {
    "aten._fused_sgd_.default": ("FusedSgdKernel.cu", "sgd_math", None),
    "aten._fused_adam_.default": ("fused_adam_utils.cuh", "adam_math", "ORIGINAL"),
    "aten._fused_adamw_.default": ("fused_adam_utils.cuh", "adam_math", "ADAMW"),
}
_COMPOUND = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "=": ""}


@cache
def _source(name: str) -> str:
    if torch.__version__.split("+")[0] != VERSION:
        raise SystemExit(
            f"torch is {torch.__version__} and the kernels read are of {VERSION}: "
            "read the new ones, then update VERSION and the digests"
        )
    with urllib.request.urlopen(_URL.format(VERSION, name), timeout=60) as reply:
        raw = reply.read()
    if hashlib.sha256(raw).hexdigest() != _FILES[name]:
        raise SystemExit(f"{name} is not the file that was read")
    return re.sub(r"//[^\n]*", "", raw.decode())


def _closing(text: str, start: int) -> int:
    """Index of the bracket that closes the one at ``start``."""
    pairs = {"(": ")", "{": "}"}
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == text[start]) - (text[i] == pairs[text[start]])
        if depth == 0:
            return i
    raise SystemExit("unbalanced brackets")


def _body(source: str, function: str) -> str:
    """The loop body of ``function``: what happens to coordinate ``ii``."""
    begin = source.index(f"void {function}(")
    loop = re.compile(r"for \(int ii = 0; ii < kILP; ii\+\+\) \{").search(source, begin)
    if loop is None:
        raise SystemExit(f"{function} is not the loop it was")
    return source[loop.end() : _closing(source, loop.end() - 1)]


def _bias_corrections(source: str) -> str:
    begin = source.index("const opmath_t bias_correction1 =")
    text = source[begin : source.index("return {", begin)]
    return text.replace("_opmath", "").replace("at::native::pow_", "pow")


def _python(expression: str) -> str:
    """A C++ expression in Python's syntax."""
    text = re.sub(r"static_cast<\w+>", "", expression)
    text = re.sub(r"r_args\[(\w+)\]\[ii\]", r"\1", text)
    text = text.replace("std::", "").replace("ADAM_MODE::", "")
    text = re.sub(r"^\s*\*\s*|(?<=\()\*", "", text)  # dereferencing a scalar
    choice = re.fullmatch(r"(.*?)\?(.*):(.*)", text, re.DOTALL)
    if choice:
        text = "({1}) if ({0}) else ({2})".format(*(g.strip() for g in choice.groups()))
    if "[" in text or "::" in text:
        raise SystemExit(f"cannot read {expression!r}")
    return " ".join(text.split())


class _Run:
    """Runs a body on names, writing down one line per arithmetic assignment."""

    def __init__(
        self, facts: dict[str, Any], names: dict[str, str], first: int
    ) -> None:
        self.facts = facts
        self.names = dict(names)
        self.first = first
        self.lines: list[tuple[str, str]] = []

    def _holds(self, condition: str) -> bool:
        return bool(eval(_python(condition), {"__builtins__": {}}, dict(self.facts)))

    def _formula(self, expression: str) -> str:
        run = self

        class Names(ast.NodeTransformer):
            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                taken = node.body if run._holds(ast.unparse(node.test)) else node.orelse
                return self.visit(taken)

            def visit_Call(self, node: ast.Call) -> ast.AST:
                function = node.func.id if isinstance(node.func, ast.Name) else "?"
                args = [self.visit(a) for a in node.args]
                if function == "fma":
                    product = ast.BinOp(args[0], ast.Mult(), args[1])
                    return ast.BinOp(product, ast.Add(), args[2])
                if function == "pow":
                    return ast.BinOp(args[0], ast.Pow(), args[1])
                if function == "sqrt":
                    return ast.Call(node.func, args, [])
                raise SystemExit(f"unknown function {function}")

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id not in run.names:
                    raise SystemExit(f"{node.id} has no meaning here")
                return ast.parse(run.names[node.id], mode="eval").body

        tree = Names().visit(ast.parse(_python(expression), mode="eval").body)
        return ast.unparse(tree)

    def _assign(self, statement: str) -> None:
        match = re.fullmatch(
            r"(?:const )?(?:auto |opmath_t )?([\w\[\]]+)\s*([-+*/]?=)\s*(.*)",
            " ".join(statement.split()),
        )
        if match is None:
            if re.fullmatch(r"opmath_t \w+", statement.strip()):
                return
            raise SystemExit(f"cannot read {statement!r}")
        target, operator, value = match.groups()
        target = _python(target)
        if _COMPOUND[operator]:
            value = f"{target} {_COMPOUND[operator]} ({value})"
        formula = self._formula(value)
        if not formula.isidentifier():
            name = f"x{self.first + len(self.lines)}"
            self.lines.append((name, formula))
            formula = name
        self.names[target] = formula

    def run(self, text: str) -> None:
        text = text.strip()
        while text:
            branch = re.match(r"if (?:constexpr )?\(", text)
            if branch is None:
                statement, text = text.split(";", 1)
                self._assign(statement)
                text = text.strip()
                continue
            taken = False
            while True:
                open_ = text.index("(")
                close = _closing(text, open_)
                holds = not taken and self._holds(text[open_ + 1 : close])
                brace = text.index("{", close)
                end = _closing(text, brace)
                if holds:
                    self.run(text[brace + 1 : end])
                    taken = True
                text = text[end + 1 :].strip()
                if re.match(r"else if (?:constexpr )?\(", text):
                    continue
                if text.startswith("else"):
                    brace = text.index("{")
                    end = _closing(text, brace)
                    if not taken:
                        self.run(text[brace + 1 : end])
                    text = text[end + 1 :].strip()
                break


def formulas(
    operation: str,
    facts: dict[str, Any],
    symbols: dict[str, str],
    coordinate: dict[str, str],
    first: int,
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """What ``operation`` does to one coordinate.

    ``facts`` are the arguments of the call as numbers, which decide the branches;
    ``symbols`` the same arguments as names; ``coordinate`` the names of what is in
    ``r_args``. Returns the lines ``name := formula``, numbered from ``first``, and
    the names left in ``r_args``.
    """
    file, function, mode = KERNELS[operation]
    source = _source(file)
    known = {
        **facts,
        "ORIGINAL": "ORIGINAL",
        "ADAMW": "ADAMW",
        "adam_mode": mode,
        "depth": len(coordinate),
    }
    run = _Run(known, {**symbols, **coordinate}, first)
    if function == "adam_math":
        run.run(_bias_corrections(source))
    run.run(_body(source, function))
    return run.lines, {slot: run.names[slot] for slot in coordinate}
