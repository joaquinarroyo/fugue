"""The process environment every executor trains under, set in one place.

Must run before torch is imported: the allocator reads ``PYTORCH_ALLOC_CONF``
and inductor its cache flags at import time. ``fugue.core.cli`` calls it at the
top, so the single process of seq and the unified model and the children MPS
spawns and Ray starts all inherit the same settings. MPS and Ray used to set
these only for themselves, so the allocator that fragments and the VRAM peak it
reports differed by executor.

No torch import here, for the reason above.
"""

from __future__ import annotations

import os

#: Applied with setdefault: an explicit setting from the user wins.
PROCESS_ENV: dict[str, str] = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
}


def setup_process_env() -> None:
    for key, value in PROCESS_ENV.items():
        os.environ.setdefault(key, value)
