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

import atexit
import os
import shutil
import tempfile
from pathlib import Path

#: Where one invocation of fugue keeps what it can throw away: the inductor
#: cache, Ray's session and Ray Tune's trials. Its children inherit it.
SCRATCH_ENV = "FUGUE_SCRATCH_DIR"

#: Applied with setdefault: an explicit setting from the user wins.
PROCESS_ENV: dict[str, str] = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
}


def scratch_dir() -> Path:
    """This invocation's scratch directory, removed when it ends.

    One per invocation, so two runs at once do not delete each other's files.
    The process that names it is the one that removes it: children (MPS
    clients, Ray workers, a campaign's cells) find the name in their
    environment, and forked ones are told apart by pid.
    """
    if SCRATCH_ENV not in os.environ:
        owner = os.getpid()
        path = Path(tempfile.gettempdir()) / f"fugue_{owner}"
        os.environ[SCRATCH_ENV] = str(path)

        def _remove() -> None:
            if os.getpid() == owner:
                shutil.rmtree(path, ignore_errors=True)

        atexit.register(_remove)
    return Path(os.environ[SCRATCH_ENV])


#: Longest directory Ray can be given. A unix socket's path holds 103 bytes on
#: macOS (107 on Linux), and Ray appends up to 64 to the directory:
#: ``/session_<date>_<time>_<pid>/sockets/plasma_store``.
_RAY_DIR_MAX = 103 - 64


def ray_session_dir() -> Path:
    """Where Ray keeps its session: the scratch directory, or a short path
    under /tmp where that one is too long for its sockets (macOS's $TMPDIR)."""
    path = scratch_dir() / "ray"
    if len(os.fsencode(path)) <= _RAY_DIR_MAX:
        return path
    return Path("/tmp") / f"fugue_ray_{os.getpid()}"


def inductor_cache_dir() -> Path:
    return scratch_dir() / "inductor"


def setup_process_env() -> None:
    for key, value in PROCESS_ENV.items():
        os.environ.setdefault(key, value)
    # Not setdefault: a compiled run wipes this directory to measure a cold
    # warmup, so it can never be the one the user keeps for their own work.
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir())


#: Ray's minimum object store. What travels through it is a job's spec and its
#: row, a few kB each.
RAY_OBJECT_STORE_MB = 78


def ray_init_kwargs(
    *, log_to_driver: bool, temp_dir: Path | None = None
) -> dict[str, object]:
    """The arguments every ``ray.init`` in fugue passes: the Ray strategy's
    and the profiler's, which measures what that one starts.

    Written once: five copies of the same call drifted only where they had a
    reason to — whether worker output reaches the driver, and where the
    session lives.
    """
    kwargs: dict[str, object] = {
        "num_cpus": os.cpu_count() or 4,
        "num_gpus": 1,
        "object_store_memory": RAY_OBJECT_STORE_MB * 1024 * 1024,
        "ignore_reinit_error": True,
        "logging_level": "error",
        "configure_logging": False,
        "log_to_driver": log_to_driver,
        "include_dashboard": False,
    }
    if temp_dir is not None:
        kwargs["_temp_dir"] = str(temp_dir)
    return kwargs
