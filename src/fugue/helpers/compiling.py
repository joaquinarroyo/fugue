"""Which ``torch.compile`` mode a run uses, and how the results record it.

Torch-free on purpose: ``fugue run --help`` lists the modes, and the parser
must not pay for importing torch to print them.
"""

from __future__ import annotations

#: The mode every executor uses unless told otherwise. One value for all four,
#: because a strategy compared against another compiled differently measures
#: the mode as much as the strategy: the 2026 campaign compiled the unified
#: model with ``reduce-overhead`` and seq/MPS/Ray with ``default``, and nothing
#: in the standard training loop required the difference.
DEFAULT_COMPILE_MODE = "reduce-overhead"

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
