"""Tests for figs.plotter filter helpers (pure DataFrame logic)."""

from __future__ import annotations

import pandas as pd

from fugue.figs.plotter import (
    _parse_filters,
    apply_col_filters,
    apply_exclude_filters,
    keep_fullest_features,
)

# ── _parse_filters ───────────────────────────────────────────────────────────


def test_parses_string_value() -> None:
    assert _parse_filters(["scheduler=asha"]) == {"scheduler": "asha"}


def test_parses_int_value() -> None:
    assert _parse_filters(["K=5"]) == {"K": 5}


def test_parses_float_value() -> None:
    assert _parse_filters(["lr=0.01"]) == {"lr": 0.01}


def test_parses_bool_true() -> None:
    assert _parse_filters(["compile=True"]) == {"compile": True}


def test_parses_bool_false() -> None:
    assert _parse_filters(["compile=False"]) == {"compile": False}


def test_strips_whitespace_in_keys() -> None:
    assert _parse_filters([" key =value"]) == {"key": "value"}


def test_skips_malformed_filter_without_equals(capsys) -> None:
    out = _parse_filters(["bogus", "K=3"])
    assert out == {"K": 3}
    captured = capsys.readouterr()
    assert "malformed" in captured.out.lower()


def test_multiple_filters_combine() -> None:
    out = _parse_filters(["scheduler=asha", "compile=True", "K=5"])
    assert out == {"scheduler": "asha", "compile": True, "K": 5}


def test_value_with_equals_in_it_keeps_first_split() -> None:
    # Only first '=' splits → "url=https://x?y=1" → {"url": "https://x?y=1"}
    assert _parse_filters(["url=https://x?y=1"]) == {"url": "https://x?y=1"}


# ── apply_col_filters ────────────────────────────────────────────────────────


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "executor": ["seq", "mp", "ray", "ray"],
            "compile": [False, True, False, True],
            "scheduler": ["", "", "asha", "fifo"],
        }
    )


def test_col_filter_keeps_matching_rows() -> None:
    out = apply_col_filters(_df(), {"executor": "ray"})
    assert len(out) == 2
    assert all(out["executor"] == "ray")


def test_col_filter_compound_and_semantics() -> None:
    out = apply_col_filters(_df(), {"executor": "ray", "compile": True})
    assert len(out) == 1
    assert out.iloc[0]["scheduler"] == "fifo"


def test_col_filter_unknown_column_warns_and_passes_through(capsys) -> None:
    out = apply_col_filters(_df(), {"nonexistent": "x"})
    assert len(out) == 4
    captured = capsys.readouterr()
    assert "not found" in captured.out.lower()


def test_col_filter_empty_dict_returns_all_rows() -> None:
    out = apply_col_filters(_df(), {})
    assert len(out) == 4


# ── apply_exclude_filters ────────────────────────────────────────────────────


def test_exclude_drops_matching_rows() -> None:
    out = apply_exclude_filters(_df(), {"executor": "ray"})
    assert len(out) == 2
    assert "ray" not in set(out["executor"])


def test_exclude_or_semantics_across_multiple_columns() -> None:
    out = apply_exclude_filters(_df(), {"executor": "seq", "compile": True})
    # seq row + the two compile=True rows → 3 dropped, 1 left
    assert len(out) == 1
    row = out.iloc[0]
    assert row["executor"] == "ray" and bool(row["compile"]) is False


def test_exclude_unknown_column_warns(capsys) -> None:
    out = apply_exclude_filters(_df(), {"nonexistent": "x"})
    assert len(out) == 4
    captured = capsys.readouterr()
    assert "not found" in captured.out.lower()


def test_exclude_then_filter_compose() -> None:
    df = apply_exclude_filters(_df(), {"executor": "seq"})
    df = apply_col_filters(df, {"compile": True})
    assert len(df) == 2
    assert set(df["executor"]) == {"mp", "ray"}


# ── keep_fullest_features ────────────────────────────────────────────────────


def _swept() -> pd.DataFrame:
    """One executor with a sweep in the results, one without any features.

    The compile half deliberately lacks ``vf:1,s:1,fl:1``: under CUDA Graph
    capture the unified model turns its ambient streams off, so the fullest
    configuration that exists there is a different string. Resolving "fullest"
    against the declaration instead of the data would empty this half.
    """
    return pd.DataFrame(
        {
            "executor": ["seq", "seq", "unified_model", "unified_model"]
            + ["unified_model", "unified_model"],
            "compile": [False, True, False, False, True, True],
            "features": ["", "", "vf:0,s:0,fl:0", "vf:1,s:1,fl:1"]
            + ["vf:1,s:0,fl:0", "vf:1,s:0,fl:1"],
            "group_id": ["g1", "g2", "g3", "g4", "g5", "g6"],
            "T_group": [100.0, 90.0, 50.0, 20.0, 45.0, 18.0],
        }
    )


def test_keeps_the_fullest_configuration_per_compile_value() -> None:
    kept, _ = keep_fullest_features(_swept())
    signatures = set(kept[kept["executor"] == "unified_model"]["features"])
    assert signatures == {"vf:1,s:1,fl:1", "vf:1,s:0,fl:1"}


def test_rows_without_a_signature_pass_through() -> None:
    kept, _ = keep_fullest_features(_swept())
    assert len(kept[kept["executor"] == "seq"]) == 2


def test_frame_without_the_column_is_returned_unchanged() -> None:
    df = _df()
    kept, _ = keep_fullest_features(df)
    assert len(kept) == len(df)


def test_individual_rows_of_dropped_groups_go_too() -> None:
    individual = pd.DataFrame({"group_id": ["g1", "g3", "g4"], "job": [1, 2, 3]})
    _, kept_individual = keep_fullest_features(_swept(), individual)
    assert kept_individual is not None
    assert set(kept_individual["group_id"]) == {"g1", "g4"}


def test_a_campaign_without_a_sweep_is_left_alone(capsys) -> None:
    df = _swept()
    single = df[df["features"].isin(["", "vf:1,s:1,fl:1", "vf:1,s:0,fl:1"])]
    kept, _ = keep_fullest_features(single)
    assert len(kept) == len(single)
    assert "[features]" not in capsys.readouterr().out


def test_ties_break_on_the_order_the_executor_declares() -> None:
    """Two configurations with the same number of flags on: the earlier feature
    wins, so the answer does not depend on how the strings sorted."""
    df = pd.DataFrame(
        {
            "executor": ["unified_model", "unified_model"],
            "compile": [False, False],
            "features": ["vf:1,s:1,fl:0", "vf:0,s:1,fl:1"],
            "group_id": ["g1", "g2"],
        }
    )
    kept, _ = keep_fullest_features(df)
    assert list(kept["features"]) == ["vf:1,s:1,fl:0"]
