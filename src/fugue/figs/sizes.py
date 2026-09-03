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

import pandas as pd

from fugue.helpers import paths
from fugue.helpers.gpu import gpu_key_from_name

#: What one job was measured to peak at. Written since the profiler started
#: separating the measurement from the budget built on it.
_MEASURED_FIELD = "vram_peak_mb"

#: The budget: the peak times a safety margin, rounded up. Right for deciding
#: how many jobs fit on a card, wrong as an answer to "what does a job cost".
_BUDGET_FIELD = "vram_mb"

#: Margin assumed for profiles written before it was recorded. It is the
#: default of `fugue profile`, and the campaign in this repository was
#: measured with it. A file that records its own margin uses that instead.
LEGACY_MARGIN = 1.1

#: Two figures this close read as one number rather than as a range.
_ONE_NUMBER_SPREAD = 1.05


@lru_cache(maxsize=1)
def all_profiles() -> dict[str, dict[str, dict[str, float]]]:
    """``ram_profiles.json``, by GPU key. Absent reads as empty, not as an error."""
    target = paths.profiles_dir() / "ram_profiles.json"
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


#: The results the current run is drawing from, when the entry point says so.
#: Without it the class map came from ``paths.runs_dir()`` while the figures
#: came from ``--runs-dir``, so a legend could describe another campaign.
_CAMPAIGN: pd.DataFrame | None = None


def set_campaign(groups: pd.DataFrame) -> None:
    """Point the size classes at the results this run is drawing."""
    global _CAMPAIGN
    _CAMPAIGN = groups
    _recorded_classes.cache_clear()


@lru_cache(maxsize=1)
def _recorded_classes() -> dict[str, dict[str, str]]:
    """``{gpu_name: {exp_id: size}}`` as the results recorded them.

    Read from the results rather than from the registry for the same reason
    :func:`figs.plotter.exp_sizes` does: the registry describes the present,
    the results describe the runs the figure is about.
    """
    if _CAMPAIGN is not None:
        frame = _CAMPAIGN
    else:
        target = paths.runs_dir() / "master_groups.csv"
        if not target.exists():
            return {}
        frame = pd.read_csv(
            target, usecols=lambda c: c in {"exp_id", "size", "gpu_name"}
        )
    if not {"exp_id", "size", "gpu_name"} <= set(frame.columns):
        return {}
    by_gpu: dict[str, dict[str, str]] = {}
    for gpu, rows in frame.dropna(subset=["size"]).groupby("gpu_name"):
        by_gpu[str(gpu)] = dict(
            rows.drop_duplicates("exp_id")[["exp_id", "size"]].to_numpy()
        )
    return by_gpu


def class_experiments(size: str, gpu_name: str | None) -> list[str]:
    """Every experiment of this size class that ran on this card.

    A class is a property of the campaign, not of one figure. Asking the
    figure's own rows made "Modelos pequeños" read 20--71 MB/job in a scatter
    that draws four experiments and 20--97 in the plot beside it that draws
    eleven — the same class, the same chapter, two numbers.
    """
    if not gpu_name:
        return []
    return sorted(
        exp
        for exp, klass in _recorded_classes().get(gpu_name, {}).items()
        if klass == size
    )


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


def _measured_peak(profile: dict[str, float]) -> float | None:
    """The peak a job was measured at, out of what the profile stores.

    Prefers the recorded measurement; failing that, divides the budget by the
    margin it was built with. Reporting the budget as if it were the
    measurement overstates every figure by that margin.
    """
    measured = profile.get(_MEASURED_FIELD)
    if measured is not None:
        return float(measured)
    budget = profile.get(_BUDGET_FIELD)
    if budget is None:
        return None
    return float(budget) / float(profile.get("margin", LEGACY_MARGIN))


#: Experiments already reported as partly unprofiled, so the warning is
#: printed once per run and not once per figure that asks.
_WARNED: set[tuple[str, str]] = set()


def _warn_partial(exp_id: str, gpu_name: str) -> None:
    if (exp_id, gpu_name) not in _WARNED:
        _WARNED.add((exp_id, gpu_name))
        print(
            f"  [WARN] {exp_id} trains models with no profile on {gpu_name}; "
            "left out of the VRAM figures of its size class"
        )


def vram_range(
    exp_ids: Iterable[str], gpu_name: str | None, reg: dict | None = None
) -> tuple[float, float] | None:
    """Lowest and highest per-job VRAM among what these experiments train.

    An experiment counts only when *every* pair it trains is profiled on this
    GPU. Taking the ones that happen to be measured would report the span of a
    subset as the span of the class: the heterogeneous experiments train six
    pairs and two of them are profiled here, so the partial answer understated
    the top of that class by more than tenfold. A missing pair is said out
    loud and the experiment is left out.

    ``None`` when that leaves nothing: a class whose models were never
    measured on this GPU is named and no figure is claimed for it.
    """
    from fugue.helpers.experiments import catalogue

    profiles = profiles_for(gpu_name)
    if not profiles or not gpu_name:
        return None
    registry = catalogue() if reg is None else reg
    values: list[float] = []
    for exp_id in exp_ids:
        pairs = model_dataset_pairs(registry.get(exp_id, {}))
        peaks = [
            _measured_peak(profiles.get(f"{model}__{dataset}") or {})
            for model, dataset in pairs
        ]
        if not peaks or any(peak is None for peak in peaks):
            _warn_partial(exp_id, gpu_name)
            continue
        values.extend(peak for peak in peaks if peak is not None)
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
