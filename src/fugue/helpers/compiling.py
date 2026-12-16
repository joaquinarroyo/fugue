"""Which ``torch.compile`` mode a run uses, and how the results record it.

Torch-free on purpose: ``fugue run --help`` lists the modes, and the parser
must not pay for importing torch to print them.
"""

from __future__ import annotations

#: The mode every strategy uses unless told otherwise: torch's own default. One
#: value for all of them, because a strategy compared against another compiled
#: differently measures the mode as much as the strategy. ``--compile-mode``
#: picks another, and the ``compile_mode`` column records which one ran.
DEFAULT_COMPILE_MODE = "default"

#: What ``--compile-mode`` accepts: the modes ``torch.compile`` documents.
COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def recorded_compile_mode(compile: bool, mode: str) -> str:
    """What the ``compile_mode`` column says: the mode, or blank when nothing
    compiled. A mode written next to ``compile=False`` would read as a
    configuration that never ran."""
    return mode if compile else ""
