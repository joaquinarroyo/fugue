"""How much of the free memory the concurrency estimator lets itself plan for.

One value for VRAM and one for RAM, each the fraction of what the machine
reports free that a layout may fill. Kept apart from :mod:`helpers.hardware`,
which imports torch, because ``fugue run --help`` and ``fugue simulate --help``
print the default and validate the flags without importing it.
"""

from __future__ import annotations

import argparse

#: Fraction of the free VRAM and of the available RAM a layout may fill, unless
#: ``--vram-safety`` / ``--ram-safety`` say otherwise. The one place it is set.
DEFAULT_SAFETY = 0.95


def safety_fraction(raw: str) -> float:
    """``argparse`` type for a safety factor: a fraction in (0, 1].

    Zero or less leaves nothing to plan with. More than one plans for memory
    that is not free, which is an OOM the estimator exists to prevent.
    """
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {raw!r}") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(
            f"expected a fraction in (0, 1], got {raw!r}: above 1 would plan "
            "for memory that is not free"
        )
    return value
