"""Tests for the data half of figs.studies.ablation.

The ablation ladder (A → B → C/C+FL and B → D → D+FL) is selected by matching
the exact ``features`` string each run recorded. A mismatch there does not
raise: the row silently drops out and the figure shows a gap, or worse, a
neighbouring config's number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fugue.core.executors.features import Rung
from fugue.figs.studies.ablation import (
    _BRANCH_COLORS,
    _BRANCH_POS,
    _BRANCH_SEPARATORS,
    ABLATION_CONFIG_LABELS,
    ABLATION_CONFIGS,
    ABLATION_ORDER,
    _ablation_rungs,
    _branch_of,
    _build_agg,
    _fmt_spd,
    _fmt_t,
    _fmt_u,
    _get_metric,
    _get_throughput,
    ablation_experiments,
    load_ablation,
)


def _rows(**over) -> pd.DataFrame:
    base = {
        "exp_id": ["E16", "E16", "E01", "E02"],
        "executor": ["unified_model"] * 3 + ["mp"],
        "compile": [False, False, False, False],
        "features": ["vf:0,s:0,fl:0", "vf:1,s:0,fl:0", "vf:1,s:1,fl:0", ""],
        "throughput_group": [100.0, 200.0, 300.0, 400.0],
        "T_group": [10.0, 5.0, 3.0, 2.0],
        "gpu_util_mean": [50.0, 60.0, 70.0, 80.0],
        "vram_peak_mb": [1000.0, 1100.0, 1200.0, 1300.0],
        "gpu_name": ["NVIDIA L4"] * 4,
    }
    base.update(over)
    return pd.DataFrame(base)


# ── Row selection ────────────────────────────────────────────────────────────


def test_only_rows_with_features_are_ablation_rows() -> None:
    out = load_ablation(_rows(exp_id=["E16"] * 3 + ["E02"]))
    assert "" not in set(out["features"])
    assert len(out) == 3


def test_any_swept_experiment_counts_no_matter_its_id() -> None:
    """Being swept is what makes an experiment part of the ablation, not being
    one of six hardcoded ids: somebody else's ablation of their own experiment
    used to draw nothing and say nothing."""
    df = _rows(exp_id=["E42", "E42", "E01", "E02"], features=["vf:0,s:0,fl:0"] * 4)
    out = load_ablation(df)
    assert set(out["exp_id"]) == {"E42", "E01", "E02"}


def test_a_production_run_is_not_an_ablation() -> None:
    """Every unified-model run records a signature, and a campaign run with and
    without --compile records exactly the C+FL and D+FL ones. Reading that as an
    ablation turns the whole campaign into a 17-experiment 'study' with four of
    six rungs empty. The baseline rung is what only a sweep produces."""
    df = _rows(
        exp_id=["E02", "E02", "E03", "E03"],
        compile=[False, True, False, True],
        features=["vf:1,s:1,fl:1", "vf:1,s:0,fl:1"] * 2,
    )
    assert ablation_experiments(df) == []
    assert load_ablation(df).empty


def test_experiments_can_still_be_restricted_explicitly() -> None:
    df = _rows(exp_id=["E16", "E16", "E01", "E02"], features=["vf:0,s:0,fl:0"] * 4)
    out = load_ablation(df, experiments=["E16"])
    assert set(out["exp_id"]) == {"E16"}


def test_ablation_experiments_puts_the_known_ladder_first() -> None:
    from fugue.figs.studies.ablation import ablation_experiments

    df = _rows(exp_id=["E02", "E01", "E16", "E99"], features=["vf:0,s:0,fl:0"] * 4)
    order = ablation_experiments(df)
    assert order[:2] == [e for e in ABLATION_ORDER if e in {"E16", "E01"}]
    assert set(order) == {"E16", "E01", "E02", "E99"}


def test_legacy_batch_rr_token_is_stripped() -> None:
    """Old rows carry a ``,br:0`` the current config strings do not have; left
    in place, every legacy run would fail to match and vanish from the figure."""
    df = _rows(
        exp_id=["E16"] * 4,
        features=["vf:1,s:0,fl:0,br:0", "vf:1,s:1,fl:1,br:1", "vf:0,s:0,fl:0", ""],
    )
    out = load_ablation(df)
    assert "vf:1,s:0,fl:0" in set(out["features"])
    assert "vf:1,s:1,fl:1" in set(out["features"])
    assert not any("br:" in f for f in out["features"])


def test_gpu_filter_is_applied() -> None:
    df = _rows()
    df.loc[0, "gpu_name"] = "Tesla T4"
    out = load_ablation(df, gpu_filter="NVIDIA L4")
    assert set(out["gpu_name"]) == {"NVIDIA L4"}


def test_missing_features_column_yields_nothing() -> None:
    df = _rows().drop(columns=["features"])
    assert load_ablation(df).empty


# ── Aggregation and lookup ───────────────────────────────────────────────────


def test_repeated_runs_of_a_config_are_averaged() -> None:
    df = pd.DataFrame(
        {
            "exp_id": ["E16", "E16"],
            "compile": [False, False],
            "features": ["vf:1,s:0,fl:0"] * 2,
            "throughput_group": [100.0, 300.0],
            "T_group": [10.0, 20.0],
            "gpu_util_mean": [50.0, 70.0],
            "vram_peak_mb": [1000.0, 2000.0],
        }
    )
    agg = _build_agg(df)
    assert len(agg) == 1
    assert agg.iloc[0]["throughput_group"] == pytest.approx(200.0)
    assert agg.iloc[0]["vram_peak_mb"] == pytest.approx(1500.0)


def test_lookup_matches_the_exact_config_of_the_ladder() -> None:
    """Config 0 is the baseline (vf:0,s:0,fl:0); config 1 adds vmap."""
    agg = _build_agg(load_ablation(_rows()))
    assert _get_throughput(agg, "E16", 0) == pytest.approx(100.0)
    assert _get_throughput(agg, "E16", 1) == pytest.approx(200.0)


def test_lookup_of_a_config_that_never_ran_is_nan() -> None:
    """A gap must read as missing, not silently borrow another config's number."""
    agg = _build_agg(load_ablation(_rows()))
    value = _get_throughput(agg, "E16", len(ABLATION_CONFIGS) - 1)
    assert np.isnan(value)


def test_lookup_of_an_absent_experiment_is_nan() -> None:
    agg = _build_agg(load_ablation(_rows()))
    assert np.isnan(_get_metric(agg, "E17", 0, "T_group"))


def test_the_ladder_configs_are_unique_and_ordered() -> None:
    """A duplicated (compile, features) pair would make two rungs read the same."""
    assert len(set(ABLATION_CONFIGS)) == len(ABLATION_CONFIGS)
    assert ABLATION_CONFIGS[0] == (False, "vf:0,s:0,fl:0")  # A, the baseline


def test_compile_and_streams_are_mutually_exclusive_in_the_ladder() -> None:
    """CUDA Graph capture rejects user-created streams, so no rung may set both."""
    for compile_, features in ABLATION_CONFIGS:
        if compile_:
            assert "s:0" in features


# ── Formatters ───────────────────────────────────────────────────────────────


def test_formatters_render_nan_as_a_dash() -> None:
    nan = float("nan")
    assert _fmt_spd(nan) == "---"
    assert _fmt_t(nan) == "---"
    assert _fmt_u(nan) == "---"


def test_formatters_render_values() -> None:
    assert "1.50" in _fmt_spd(1.5)
    assert _fmt_t(12.34) != "---"
    assert _fmt_u(55.5) != "---"


# ── What the figures call the rungs ──────────────────────────────────────────


def test_the_labels_are_the_rungs_own_names() -> None:
    """They were six strings in ``figs``, positional against the sweep.

    Rename a rung there and the figures kept printing the old word; add one and
    it was drawn under its predecessor's name, because ``zip`` stops at the
    shorter list. The executor that declares the ladder declares what to call
    each step of it.
    """
    rungs = _ablation_rungs()
    assert [rung.name for rung in rungs] == ABLATION_CONFIG_LABELS
    assert len(ABLATION_CONFIG_LABELS) == len(ABLATION_CONFIGS)


def test_a_rung_that_declares_no_short_name_falls_back_to_its_id() -> None:
    """A plugin's sweep is not required to think about figures."""
    assert Rung("C+FL: +streams +fused_loss", False, ()).name == "C+FL"
    assert Rung("C+FL: +streams +fused_loss", False, (), short="fl").name == "fl"


def test_the_ladder_lays_itself_out_from_the_branches() -> None:
    """Positions, colours and separators all follow from what a rung declares.

    Bars a step apart inside a branch, a wider gap between branches, and a
    separator at the midpoint of each gap: the three of them used to be
    literals — ``[0, 0.7, 1.8, 2.5, 3.6, 4.3]``, six hex colours and
    ``1.25``/``3.05`` — aligned to the sweep by hand.
    """
    rungs = _ablation_rungs()
    assert len(_BRANCH_POS) == len(rungs) == len(_BRANCH_COLORS)
    assert list(np.diff(_BRANCH_POS)) == pytest.approx([0.7, 1.1, 0.7, 1.1, 0.7])
    # One separator per gap, each between the branches it divides.
    assert len(_BRANCH_SEPARATORS) == 2
    for sep, (before, after) in zip(_BRANCH_SEPARATORS, [(1, 2), (3, 4)]):
        assert _BRANCH_POS[before] < sep < _BRANCH_POS[after]
    # A branch darkens as it goes: no two rungs of one branch share a colour.
    for branch in ("trunk", "streams", "compile"):
        shades = [
            colour
            for rung, colour in zip(rungs, _BRANCH_COLORS)
            if _branch_of(rung) == branch
        ]
        assert len(set(shades)) == len(shades)
