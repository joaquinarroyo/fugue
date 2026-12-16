"""One start-up for every process that trains, and one way in.

A job trains in the launching process (seq, the unified model), in an MPS
client (a fresh interpreter), in a Ray actor or a Ray Tune trial (a Ray
worker), or — for the unified model's compile cache — in a helper subprocess.
Each used to set itself up with its own copy of the same lines, and a copy that
missed one trained differently from the rest: ``cudnn.benchmark`` was assigned
in four places.

:func:`run_unit` is the way in: a process that trains is handed the
strategy's slug, not its class, and finds the trainer in the catalog. A spawned
MPS client or a Ray worker therefore imports only what the strategy it trains
needs, and a plugin's strategy reaches it the same way a built-in one does.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

from fugue.helpers.registries import Registries
from fugue.helpers.utils import Utils

if TYPE_CHECKING:
    from fugue.training.trainer import Unit, UnitOptions

#: torch's intra-op thread count in the launching process, recorded before
#: anything changed it (see ``core.cli``). A Ray worker gets one thread from
#: its ``num_cpus``; an MPS client gets torch's default — so the recorded value
#: is what makes every strategy train with the same number.
INTRAOP_THREADS_ENV = "FUGUE_INTRAOP_THREADS"


def bootstrap(gpu_index: int) -> tuple[torch.device, str]:
    """Set this process up to train on ``gpu_index``; returns the device.

    * Determinism: the launching process's choice reaches a worker only
      through the environment (see ``Utils.apply_inherited_determinism``).
    * The card: a worker resolves its own profiles, and device 0 is not
      necessarily the one this run is on.
    * Intra-op threads, as recorded in ``$FUGUE_INTRAOP_THREADS``.
    * cuDNN benchmark mode unless the run asked for determinism: assigning
      True unconditionally made the request a no-op.

    Idempotent: calling it again in the same process changes nothing. No
    per-process memory cap — no strategy has one, and it changed what the
    caching allocator keeps and so the VRAM peak recorded.
    """
    Utils.apply_inherited_determinism()
    Registries.use_gpu(gpu_index)
    threads = os.environ.get(INTRAOP_THREADS_ENV)
    if threads:
        torch.set_num_threads(int(threads))
    device, device_type = Utils.get_device(gpu_index)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic
    return device, device_type


def run_unit(slug: str, unit: Unit, opts: UnitOptions) -> dict[str, Any]:
    """Train ``unit`` with the trainer of the strategy registered as ``slug``.

    Builds the trainer here, in the process that trains — which is what sets
    the process up (see :func:`bootstrap`) — and returns the unit's row.
    """
    from fugue.strategies.catalog import get_strategy

    trainer_cls = get_strategy(slug).load_trainer()
    return trainer_cls(opts).run(unit)
