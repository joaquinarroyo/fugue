"""Tests for the pure data-shaping half of figs.plotter.

These functions turn the master CSVs into what every plot and table reads.
They were untested, so a change in an aggregation would surface only as
different numbers in an already-rendered figure.
"""

from __future__ import annotations

import colorsys

import matplotlib.colors
import numpy as np
import pandas as pd
import pytest

from fugue.figs.plotter import (
    EXECUTOR_COLORS,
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


def test_compound_grouping_keeps_the_colour_of_each_executor() -> None:
    """A scheduler splits Ray into four series; it does not repaint the rest.

    Cycling a categorical map over every key gave the baseline, MPS and the
    unified model one colour in the base figures and another in the HPO ones.
    """
    keys = ["Baseline", "MPS", "Ray (asha)", "Ray (fifo)"]
    palette = make_series_palette(keys, ["executor", "scheduler"])
    assert palette["Baseline"] == EXECUTOR_COLORS["seq"]
    assert palette["MPS"] == EXECUTOR_COLORS["mp"]


def test_the_variants_of_one_executor_are_shades_of_its_colour() -> None:
    keys = ["Ray (asha)", "Ray (fifo)", "Ray (median)"]
    palette = make_series_palette(keys, ["executor", "scheduler"])

    def hue(color: str) -> float:
        return colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(color))[0]

    ray = hue(EXECUTOR_COLORS["ray"])
    for shade in palette.values():
        gap = abs(hue(shade) - ray)
        assert min(gap, 1 - gap) < 0.01  # only the lightness moves, up to rounding
    assert len(set(palette.values())) == len(keys)  # and it moves enough


def test_a_series_naming_no_executor_still_gets_its_own_colour() -> None:
    palette = make_series_palette(["compile=True", "compile=False"], ["compile"])
    assert len(set(palette.values())) == 2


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


# ── What the faceted scatters name ───────────────────────────────────────────
#
# There is no "which experiments does the scatter draw" any more: it draws all
# of them. The four hand-picked ones existed because a name on every point of
# fifteen could not be read, and faceting by size class with only the ends
# named removed the reason for the cap.


def _panel(rows):
    """(executor, x, y) triples as the frame `_worth_naming` expects."""
    return pd.DataFrame(
        [
            {"exp_id": f"E{i:02d}", "executor": e, "x": x, "y": y, "_nx": x, "_ny": y}
            for i, (e, x, y) in enumerate(rows, 1)
        ]
    )


def test_names_the_best_and_the_worst_on_the_outcome_axis() -> None:
    """The vertical axis is the outcome; the horizontal one is what it cost.

    E02 is furthest right and E03 furthest left, and neither is named: only y
    decides.
    """
    from fugue.figs.plotter import _worth_naming

    panel = _panel(
        [("mp", 0.5, 0.1), ("ray", 0.9, 0.5), ("mp", 0.1, 0.6), ("ray", 0.5, 0.9)]
    )
    named = _worth_naming(panel)
    assert set(named["exp_id"]) == {"E01", "E04"}


def test_the_baseline_is_never_named() -> None:
    """It is the reference both axes are taken against, not a competitor.

    Left in, it wins "worst" outright in the utilisation scatter — it is the
    slowest by construction, since every other time is divided by its own.
    """
    from fugue.figs.plotter import BASELINE, _worth_naming

    panel = _panel(
        [(BASELINE, 0.9, 0.9), ("mp", 0.1, 0.1), ("ray", 0.5, 0.5), ("mp", 0.7, 0.7)]
    )
    named = _worth_naming(panel)
    assert BASELINE not in set(named["executor"])
    assert set(named["exp_id"]) == {"E02", "E04"}


def test_nothing_but_the_baseline_disqualifies_a_point() -> None:
    """Crowding does not change which run was the best.

    A point a class summary would sit on is still named, and drawn over the
    summary: the two ends are what the panel is for, and a summary is derived
    from them.
    """
    from fugue.figs.plotter import _worth_naming

    panel = _panel([("mp", 0.1, 0.1), ("ray", 0.5, 0.5), ("mp", 0.9, 0.9)])
    assert set(_worth_naming(panel)["exp_id"]) == {"E01", "E03"}


def test_a_panel_with_one_point_names_nothing() -> None:
    """It used to name it once, having deduplicated best and worst into one.

    Naming it at all is the part that was wrong: the rule answers "which run
    was the best of this panel and which the worst", and a panel holding one
    point has nobody to compare it against. It came out ringed in dark and
    labelled anyway, as if it had won something — which is what the HPO
    scatters looked like, four experiments split across three size classes.
    """
    from fugue.figs.plotter import _worth_naming

    assert _worth_naming(_panel([("mp", 0.3, 0.4)])).empty
    # Two is where the comparison starts existing, and both ends are named.
    two = _worth_naming(_panel([("mp", 0.3, 0.4), ("ray", 0.8, 0.9)]))
    assert set(two["exp_id"]) == {"E01", "E02"}


def test_a_panel_of_baselines_names_nothing() -> None:
    from fugue.figs.plotter import BASELINE, _worth_naming

    named = _worth_naming(_panel([(BASELINE, 0.2, 0.2)]))
    assert named.empty


def test_ratios_are_averaged_geometrically() -> None:
    """Halving and doubling have to cancel; the arithmetic mean says 1.25."""
    from fugue.figs.plotter import geometric_mean

    assert geometric_mean([0.5, 2.0]) == pytest.approx(1.0)
    assert geometric_mean([]) != geometric_mean([])  # nan, not a crash
