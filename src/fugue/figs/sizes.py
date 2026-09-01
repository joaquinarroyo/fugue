"""What a size class costs in VRAM, read from the profiles instead of typed.

``small`` / ``medium`` / ``large`` are the experiment's own declaration; what
each one *means* in memory is a measurement. The legends and the table headers
used to carry that measurement as a literal — "<100 MB/job", "~230", "~450" —
in the translation table, one copy per language and per table. Those numbers
came out of ``fugue profile``: re-profiling, running on another card, or adding
an experiment with a different model turned them into a claim about a suite
that no longer exists, and nothing in the pipeline would have said so.

So the classes carry names here and the figure per job is looked up in
``registry/ram_profiles.json``, under the GPU the results were recorded on. No
profile for that GPU means no number, never another card's: the profiles are
namespaced by device because that is the only way the figure is true.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

from fugue.helpers import paths
from fugue.helpers.gpu import gpu_key_from_name

#: What the profiler records per (model, dataset) — VRAM of one job.
_VRAM_FIELD = "vram_mb"

#: Two figures this close read as one number rather than as a range.
_ONE_NUMBER_SPREAD = 1.05


@lru_cache(maxsize=1)
def all_profiles() -> dict[str, dict[str, dict[str, float]]]:
    """``ram_profiles.json``, by GPU key. Absent reads as empty, not as an error."""
    target = paths.registry_dir() / "ram_profiles.json"
    if not target.exists():
        return {}
    with target.open(encoding="utf-8") as fh:
        loaded: dict[str, dict[str, dict[str, float]]] = json.load(fh)
    return loaded


def profiles_for(gpu_name: str | None) -> dict[str, dict[str, float]]:
    """Profiles measured on this GPU, empty when it has none of its own.

    Deliberately without a fallback to whatever bucket exists: borrowing
    another card's numbers is how a legend ends up stating a figure that was
    never measured on the device the figure is about.
    """
    if not gpu_name:
        return {}
    return all_profiles().get(gpu_key_from_name(gpu_name), {})


def model_dataset_pairs(cfg: dict) -> list[tuple[Any, Any]]:
    """What this experiment trains, asked of its workload.

    Not tested against the ``multi_model`` slug: the registry exists so
    somebody else's heterogeneous workload works too, and this is the hook
    that answers it. A workload the registry does not know falls back to the
    ordinary single pair.
    """
    from fugue.core.workloads import workload_class

    try:
        return workload_class(cfg.get("type")).model_dataset_pairs(cfg)
    except (ValueError, NotImplementedError):
        return [(cfg.get("model"), cfg.get("dataset"))]


def vram_range(
    exp_ids: Iterable[str], gpu_name: str | None, reg: dict | None = None
) -> tuple[float, float] | None:
    """Lowest and highest per-job VRAM among what these experiments train.

    ``None`` when nothing is profiled: a size class whose models were never
    measured on this GPU is named and left at that.
    """
    from fugue.helpers.experiments import catalogue

    profiles = profiles_for(gpu_name)
    if not profiles:
        return None
    registry = catalogue() if reg is None else reg
    values: list[float] = []
    for exp_id in exp_ids:
        for model, dataset in model_dataset_pairs(registry.get(exp_id, {})):
            profile = profiles.get(f"{model}__{dataset}")
            if profile and profile.get(_VRAM_FIELD) is not None:
                values.append(float(profile[_VRAM_FIELD]))
    if not values:
        return None
    return min(values), max(values)


def vram_note(
    exp_ids: Iterable[str], gpu_name: str | None, reg: dict | None = None
) -> str:
    """``≈229 MB/job`` or ``20–90 MB/job``; empty when nothing is profiled.

    A class of one model states its figure; a class spanning several states
    the span, because an average over models of different appetite is a number
    none of them has.
    """
    span = vram_range(exp_ids, gpu_name, reg)
    if span is None:
        return ""
    lo, hi = span
    if hi <= lo * _ONE_NUMBER_SPREAD:
        return f"≈{hi:.0f} MB/job"
    return f"{lo:.0f}–{hi:.0f} MB/job"


def vram_note_tex(
    exp_ids: Iterable[str], gpu_name: str | None, reg: dict | None = None
) -> str:
    """The same figure spelled for LaTeX, or empty when nothing is profiled."""
    span = vram_range(exp_ids, gpu_name, reg)
    if span is None:
        return ""
    lo, hi = span
    if hi <= lo * _ONE_NUMBER_SPREAD:
        return rf"$\approx\!{hi:.0f}$\,MB/\emph{{job}}"
    return rf"${lo:.0f}$--${hi:.0f}$\,MB/\emph{{job}}"
