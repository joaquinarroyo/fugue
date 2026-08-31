"""Tests for figs.plotter.exp_sizes — where a run's size class comes from.

``size`` is recorded in master_groups.csv at run time. Deriving it from
``registry/experiments.json`` instead means editing an experiment silently
relabels every historical figure: the registry describes the present, the
results describe the past.
"""

from __future__ import annotations

import pandas as pd

from fugue.figs.plotter import exp_sizes


def test_prefers_the_recorded_size_over_the_registry() -> None:
    """E01 is 'medium' in the registry; a results file saying otherwise wins."""
    df = pd.DataFrame({"exp_id": ["E01", "E01"], "size": ["large", "large"]})
    assert exp_sizes(df).tolist() == ["large", "large"]


def test_falls_back_to_the_registry_without_the_column() -> None:
    """Results files written before `size` was a column must still plot."""
    df = pd.DataFrame({"exp_id": ["E01", "E03"]})
    sizes = exp_sizes(df).tolist()
    assert all(s in {"small", "medium", "large", "mixed", "?"} for s in sizes)


def test_fills_gaps_from_the_registry() -> None:
    df = pd.DataFrame({"exp_id": ["E01", "E01"], "size": ["large", None]})
    out = exp_sizes(df).tolist()
    assert out[0] == "large"
    assert out[1] not in (None, float("nan"))


def test_matches_the_registry_on_the_shipped_results() -> None:
    """Sanity check on real data: swapping the source changed no figure."""
    from pathlib import Path

    from fugue.helpers import paths

    groups = Path(paths.runs_dir()) / "master_groups.csv"
    if not groups.exists():  # pragma: no cover - results are optional
        return
    df = pd.read_csv(groups)
    if "size" not in df.columns:  # pragma: no cover
        return
    from fugue.figs.plotter import _get_exp_size

    derived = df["exp_id"].apply(_get_exp_size)
    assert (exp_sizes(df) == derived).all()
