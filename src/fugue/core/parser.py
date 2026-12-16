"""``fugue run``'s command line: the half of it that costs nothing to read.

Split from ``core/cli.py``, which is the other half — the runner, and with it
torch, ray and the whole registry of models and datasets. A parser is a
description of what may be asked for, built out of registries that are already
torch-free by design (strategies, workloads, tasks), and printing it should not
import a training framework. It did: `fugue run --help` took 1.5 s and half a
gigabyte to list its flags, and every test that asks the parser what it accepts
paid the same.

So the entry point lives here, and reaches for the runner only once there is
something to run:

    fugue run --help    ->  parse, print, exit          (no torch)
    fugue run --exp demo-ensemble ->  parse, then import cli      (torch, as it must)

``core/commands.py`` dispatches ``run`` to this module for that reason. The
flags themselves are declared in :mod:`core.options`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from fugue.core.options import add_options, validate_inputs


class RunParser(argparse.ArgumentParser):
    """An argparse parser that checks the whole command line once parsed.

    argparse stops at the first value it refuses, so a command line with three
    mistakes took three attempts to get right. Ranges, registries and which
    strategy accepts what are checked by :func:`~core.options.validate_inputs`
    instead, and every problem is reported in one go.
    """

    def parse_args(  # type: ignore[override]
        self, args: Sequence[str] | None = None, namespace: Any = None
    ) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        if errors := validate_inputs(parsed):
            self.error("invalid arguments:\n  " + "\n  ".join(errors))
        return parsed


def build_parser() -> RunParser:
    """Construct the CLI argument parser.

    Extracted so tests can introspect the parser contract without spawning a
    subprocess or running an actual experiment.
    """
    parser = RunParser(prog="fugue run", description="Run one experiment")
    add_options(parser)
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """``fugue run``: parse here, execute in ``core/cli.py``.

    The split is the point. Everything above this line reads registries that
    cost nothing, so ``--help`` and a rejected flag answer in milliseconds; the
    import below is what a real run pays for, and it happens after the command
    line has been accepted.
    """
    args = build_parser().parse_args(argv)

    from fugue.core.cli import execute

    return execute(args)
