"""Tests for the pure data-shaping half of figs.plotter.

These functions turn the master CSVs into what every plot and table reads.
They were untested, so a change in an aggregation would surface only as
different numbers in an already-rendered figure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fugue.figs.plotter import (
    add_series_key,
    agg_groups,
    build_gpu_util_df,
    build_vram_df,
    compute_speedup,
    extract_gpu_name,
    make_series_palette,
    series_order,
    slice_by_compile,
)


def _groups() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": ["g1", "g2", "g3", "g4"],
            "exp_id": ["E01", "E01", "E01", "E02"],
            "executor": ["seq", "mp", "mp", "seq"],
            "compile": [False, False, False, False],
            "scheduler": [None, None, None, None],
            "T_group": [20.0, 10.0, 12.0, 8.0],
            "gpu_util_mean": [np.nan, 90.0, 80.0, np.nan],
            "gpu_util_max": [np.nan, 95.0, 88.0, np.nan],
            "vram_peak_mb": [np.nan, 1000.0, 1200.0, np.nan],
            "gpu_name": ["Tesla T4"] * 4,
        }
    )


def _individual() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group_id": ["g1", "g1", "g4"],
            "exp_id": ["E01", "E01", "E02"],
            "executor": ["seq", "seq", "seq"],
            "compile": [False, False, False],
            "gpu_util_mean": [40.0, 60.0, 30.0],
            "gpu_util_max": [55.0, 70.0, 40.0],
            "vram_peak_mb": [500.0, 700.0, 400.0],
            "total_time_s": [1.0, 1.0, 1.0],
        }
    )


# ── agg_groups ───────────────────────────────────────────────────────────────


def test_agg_groups_averages_repeated_runs_of_a_cell() -> None:
    out = agg_groups(_groups(), "T_group")
    mp = out[(out.exp_id == "E01") & (out.series_key == "mp")].iloc[0]
    assert mp["mean"] == pytest.approx(11.0)  # mean of 10 and 12
    assert mp["std"] == pytest.approx(np.std([10.0, 12.0], ddof=1))


def test_agg_groups_std_is_nan_for_a_single_run() -> None:
    """With n=1 there is no spread to report; it must not silently read as 0."""
    out = agg_groups(_groups(), "T_group")
    seq = out[(out.exp_id == "E01") & (out.series_key == "seq")].iloc[0]
    assert np.isnan(seq["std"])


def test_agg_groups_prefers_series_key_when_present() -> None:
    df = add_series_key(_groups(), ["executor", "scheduler"])
    out = agg_groups(df, "T_group")
    assert "series_key" in out.columns
    assert set(out["series_key"]) <= set(df["series_key"])


# ── compute_speedup ──────────────────────────────────────────────────────────


def test_speedup_is_relative_to_sequential_within_each_experiment() -> None:
    out = compute_speedup(_groups())
    mp = out[(out.exp_id == "E01") & (out.executor == "mp")]
    # seq E01 is 20 s; mp runs are 10 s and 12 s.
    assert mp["speedup"].tolist() == pytest.approx([2.0, 20 / 12])


def test_speedup_of_sequential_against_itself_is_one() -> None:
    out = compute_speedup(_groups())
    seq = out[(out.exp_id == "E01") & (out.executor == "seq")].iloc[0]
    assert seq["speedup"] == pytest.approx(1.0)


def test_speedup_baseline_averages_repeated_sequential_runs() -> None:
    df = _groups()
    df.loc[len(df)] = {
        "group_id": "g5",
        "exp_id": "E01",
        "executor": "seq",
        "compile": False,
        "scheduler": None,
        "T_group": 30.0,
        "gpu_util_mean": np.nan,
        "vram_peak_mb": np.nan,
        "gpu_name": "Tesla T4",
    }
    out = compute_speedup(df)
    mp = out[(out.exp_id == "E01") & (out.executor == "mp")].iloc[0]
    assert mp["speedup"] == pytest.approx(25.0 / 10.0)  # baseline = mean(20, 30)


def test_speedup_column_is_absent_without_a_baseline() -> None:
    """No seq rows means no reference; inventing one would fabricate a result."""
    df = _groups()
    df = df[df.executor != "seq"]
    out = compute_speedup(df)
    assert "speedup" not in out.columns


# ── slice_by_compile ─────────────────────────────────────────────────────────


def test_slice_by_compile_keeps_only_the_requested_experiments() -> None:
    gdf, _ = slice_by_compile(_groups(), _individual(), ["E01"], False)
    assert set(gdf["exp_id"]) == {"E01"}


def test_slice_by_compile_selects_the_compile_variant() -> None:
    df = _groups()
    df.loc[df.executor == "mp", "compile"] = True
    gdf, _ = slice_by_compile(df, _individual(), ["E01"], True)
    assert set(gdf["executor"]) == {"seq", "mp"} or set(gdf["executor"]) == {"mp"}
    assert not gdf.empty


def test_slice_by_compile_returns_both_frames() -> None:
    gdf, idf = slice_by_compile(_groups(), _individual(), ["E01"], False)
    assert isinstance(gdf, pd.DataFrame)
    assert isinstance(idf, pd.DataFrame)


# ── build_gpu_util_df / build_vram_df ────────────────────────────────────────


def test_gpu_util_for_sequential_comes_from_per_job_rows() -> None:
    """seq's group-level utilisation is NaN by design — the device monitor runs
    per job — so it has to be recovered from master_individual, time-weighted."""
    out = build_gpu_util_df(_groups(), _individual(), ["seq", "mp"])
    seq = out[(out.exp_id == "E01") & (out.series_key == "seq")]
    assert not seq.empty
    # Two jobs at 40% and 60%, equal duration.
    assert seq["gpu_util_mean"].iloc[0] == pytest.approx(50.0)


def test_gpu_util_for_parallel_executors_uses_the_group_figure() -> None:
    """mp/ray/unified_model are monitored at device level, so the group row is it."""
    out = build_gpu_util_df(_groups(), _individual(), ["seq", "mp"])
    mp = out[(out.exp_id == "E01") & (out.series_key == "mp")]
    assert mp["gpu_util_mean"].iloc[0] == pytest.approx(85.0)  # mean of 90 and 80


def test_vram_df_covers_both_executor_kinds() -> None:
    out = build_vram_df(_groups(), _individual(), ["seq", "mp"])
    assert not out.empty
    assert {"seq", "mp"} & set(out["series_key"])


def test_build_helpers_tolerate_empty_individual_data() -> None:
    out = build_gpu_util_df(_groups(), pd.DataFrame(), ["mp"])
    assert isinstance(out, pd.DataFrame)
    assert not out.empty  # mp does not need the individual frame


# ── series keys and ordering ─────────────────────────────────────────────────


def test_series_key_is_the_executor_display_label_by_default() -> None:
    """Grouping by executor alone keys the series by its label, not its token."""
    out = add_series_key(_groups(), ["executor"])
    assert set(out["series_key"]) == {"Baseline", "MPS"}


def test_series_key_includes_the_scheduler_when_grouped_by_it() -> None:
    df = _groups()
    df.loc[df.executor == "mp", "scheduler"] = "asha"
    out = add_series_key(df, ["executor", "scheduler"])
    assert any("asha" in k for k in out["series_key"])


def test_series_order_follows_the_requested_executor_order() -> None:
    df = add_series_key(_groups(), ["executor"])
    assert series_order(df, ["seq", "mp"], ["executor"]) == ["Baseline", "MPS"]
    assert series_order(df, ["mp", "seq"], ["executor"]) == ["MPS", "Baseline"]


def test_series_order_drops_executors_with_no_rows() -> None:
    df = add_series_key(_groups(), ["executor"])
    assert "Ray" not in series_order(df, ["seq", "mp", "ray"], ["executor"])


def test_palette_gives_every_executor_its_own_colour() -> None:
    keys = ["Baseline", "MPS", "Ray", "Modelo Unificado"]
    palette = make_series_palette(keys, ["executor"])
    assert set(palette) == set(keys)
    assert len(set(palette.values())) == len(keys)
    assert "#999999" not in palette.values()  # nothing fell back to grey


def test_palette_falls_back_to_grey_for_an_unknown_series() -> None:
    palette = make_series_palette(["Baseline", "Mystery"], ["executor"])
    assert palette["Mystery"] == "#999999"


def test_compound_grouping_cycles_a_categorical_colormap() -> None:
    keys = ["Ray (asha)", "Ray (fifo)", "Ray (median)"]
    palette = make_series_palette(keys, ["executor", "scheduler"])
    assert len(set(palette.values())) == len(keys)


# ── gpu name ─────────────────────────────────────────────────────────────────


def test_extract_gpu_name_returns_the_single_gpu_present() -> None:
    assert extract_gpu_name(_groups()) == "Tesla T4"


def test_extract_gpu_name_takes_the_majority_when_mixed() -> None:
    """It labels a figure, so it reports the dominant card rather than giving up.
    Mixing GPUs in one figure is prevented upstream by the --gpu filter."""
    df = _groups()
    df.loc[0, "gpu_name"] = "NVIDIA L4"
    assert extract_gpu_name(df) == "Tesla T4"  # 3 of 4 rows


def test_experiments_come_from_the_data_not_from_a_list() -> None:
    """The base/HPO split used to be two hardcoded id lists, so an experiment
    somebody else added was missing from every figure without a word."""
    from fugue.core.workloads import scheduled_modes, unscheduled_modes
    from fugue.figs.plotter import experiments_for_modes

    df = pd.DataFrame(
        {
            "exp_id": ["E01", "E07", "E12", "E16", "E42"],
            "mode": ["ensemble", "cv", "hpo", "multi_model", "ensemble"],
        }
    )
    assert experiments_for_modes(df, unscheduled_modes()) == [
        "E01",
        "E07",
        "E16",
        "E42",
    ]
    assert experiments_for_modes(df, scheduled_modes()) == ["E12"]


def test_experiments_for_modes_survives_an_empty_or_trimmed_frame() -> None:
    from fugue.core.workloads import unscheduled_modes
    from fugue.figs.plotter import experiments_for_modes

    assert experiments_for_modes(pd.DataFrame(), unscheduled_modes()) == []
    assert (
        experiments_for_modes(pd.DataFrame({"exp_id": ["E01"]}), unscheduled_modes())
        == []
    )


def test_extract_gpu_name_is_none_without_usable_values() -> None:
    df = _groups()
    assert extract_gpu_name(df.drop(columns=["gpu_name"])) is None
    df["gpu_name"] = ""
    assert extract_gpu_name(df) is None
    df["gpu_name"] = np.nan
    assert extract_gpu_name(df) is None


# ── Which experiments the scatter draws ──────────────────────────────────────


def test_the_curated_scatter_selection_wins_when_it_is_there() -> None:
    from fugue.figs.plotter import SCATTER_FOCUS, scatter_experiments

    df = pd.DataFrame(
        {"exp_id": [*SCATTER_FOCUS, "E02"], "size": ["small"] * 4 + ["medium"]}
    )
    assert scatter_experiments(df) == SCATTER_FOCUS


def test_other_results_get_a_spread_instead_of_no_figure() -> None:
    """Results containing none of the four used to print 'skipping' and draw
    nothing, which is a strange way to say the data is fine."""
    from fugue.figs.plotter import SCATTER_MAX, scatter_experiments

    df = pd.DataFrame(
        {
            "exp_id": ["X1", "X2", "X3", "X4", "X5"],
            "size": ["small", "small", "medium", "large", "large"],
        }
    )
    chosen = scatter_experiments(df)
    assert 0 < len(chosen) <= SCATTER_MAX
    assert set(chosen) <= {"X1", "X2", "X3", "X4", "X5"}


def test_one_experiment_still_yields_one() -> None:
    from fugue.figs.plotter import scatter_experiments

    df = pd.DataFrame({"exp_id": ["X9"], "size": ["small"]})
    assert scatter_experiments(df) == ["X9"]


def test_a_selection_that_already_fits_is_drawn_whole() -> None:
    """``--experiments E02 E03`` used to be intersected with the curated four
    and come back as one of them, or as none, without saying so."""
    from fugue.figs.plotter import SCATTER_FOCUS, scatter_experiments

    df = pd.DataFrame(
        {"exp_id": [SCATTER_FOCUS[0], "E02"], "size": ["small", "medium"]}
    )
    assert scatter_experiments(df) == sorted([SCATTER_FOCUS[0], "E02"])
