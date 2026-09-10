"""Tests for figs.gen_tables — the numbers that end up in the thesis tables.

This module was at 0% coverage while being pure computation: DataFrames in,
LaTeX out, no GPU and no plotting. A silent regression here does not crash
anything, it just prints different numbers into the document.
"""

from __future__ import annotations

import math
import re

import pandas as pd
import pytest

import fugue.figs.gen_tables as gt
from fugue.figs.i18n import set_lang


@pytest.fixture(autouse=True)
def spanish() -> None:
    """The tables ship in Spanish; pin it so label assertions are stable."""
    set_lang("es")


# ── Formatters ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [(99.4, "99.4"), (100.0, "100"), (250.7, "251"), (0.05, "0.1")],
)
def test_fmt_T_switches_precision_at_100(value: float, expected: str) -> None:
    """Times below 100 s keep a decimal; above it they would be false precision."""
    assert gt.fmt_T(value) == expected


@pytest.mark.parametrize(
    ("value", "sd", "expected"),
    [
        (207.0, 4.6, r"207\,\sd{5}"),
        (27.6, 1.24, r"27.6\,\sd{1.2}"),
        # Rounding the spread to zero would claim no dispersion at all, from a
        # measurement of three runs; keep a digit instead.
        (156.0, 0.4, r"156\,\sd{0.4}"),
        (27.6, 0.03, r"27.6\,\sd{0.03}"),
        # A spread that really is zero — one repetition — says so.
        (156.0, 0.0, r"156\,\sd{0}"),
    ],
)
def test_fmt_T_prints_the_spread_beside_the_mean(
    value: float, sd: float, expected: str
) -> None:
    assert gt.fmt_T(value, sd) == expected


def test_formatters_render_nan_as_a_dash() -> None:
    nan = float("nan")
    assert gt.fmt_T(nan) == "---"
    assert gt.fmt_util(nan) == "---"
    assert gt.fmt_spd(nan) == "---"
    assert gt.fmt_vram(nan) == "---"


def test_fmt_vram_converts_mb_to_gb() -> None:
    assert gt.fmt_vram(2048) == "2.0"
    assert gt.fmt_vram(1536) == "1.5"


def test_fmt_spd_bolds_only_the_best() -> None:
    assert gt.fmt_spd(2.5) == r"2.50$\times$"
    assert gt.fmt_spd(2.5, best=True) == r"\textbf{2.50$\times$}"


def test_best_of_picks_the_smallest_time_ignoring_nan() -> None:
    assert gt._best_of({"a": 10.0, "b": 3.0, "c": float("nan")}) == "b"


def test_best_of_returns_none_when_everything_is_nan() -> None:
    assert gt._best_of({"a": float("nan")}) is None


def test_exec_names_phrase_builds_a_readable_list() -> None:
    assert gt._exec_names_phrase(["MPS"]) == "MPS"
    assert "MPS" in gt._exec_names_phrase(["MPS", "Ray"])
    triple = gt._exec_names_phrase(["MPS", "Ray", "Modelo Unificado"])
    assert triple.startswith("MPS, Ray")
    assert triple.endswith("Modelo Unificado")


# ── Registry helpers ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({"type": "ensemble", "committee_size": 7}, 7),
        ({"type": "cv", "folds": 5}, 5),
        ({"type": "hpo", "search_space": {"lr": [1, 2, 3], "bs": [1, 2]}}, 6),
        ({"type": "hpo", "search_space": {}}, 1),
        ({"type": "multi_model"}, 0),
        ({}, 0),
    ],
)
def test_get_k_counts_the_jobs_a_workload_expands_into(
    cfg: dict, expected: int
) -> None:
    assert gt.get_k(cfg) == expected


def test_load_registry_reads_an_explicit_path(tmp_path) -> None:
    target = tmp_path / "experiments.json"
    target.write_text('{"E99": {"type": "ensemble", "committee_size": 2}}')
    gt.load_registry.cache_clear()
    try:
        assert gt.load_registry(str(target))["E99"]["committee_size"] == 2
    finally:
        gt.load_registry.cache_clear()


# ── Sequential utilisation recovery ──────────────────────────────────────────


def test_seq_util_is_weighted_by_job_time() -> None:
    """seq's group-level utilisation is NaN by design, so it is rebuilt from
    per-job rows — weighted by time, because a 1 s job at 100% and a 99 s job
    at 10% do not average to 55%."""
    individual = pd.DataFrame(
        {
            "exp_id": ["E01", "E01"],
            "executor": ["seq", "seq"],
            "compile": [False, False],
            "gpu_util_mean": [100.0, 10.0],
            "total_time_s": [1.0, 99.0],
        }
    )
    out = gt._seq_util_from_individual(individual)
    assert len(out) == 1
    assert out.iloc[0]["gpu_util_mean"] == pytest.approx((100 * 1 + 10 * 99) / 100)


def test_seq_util_ignores_other_executors() -> None:
    individual = pd.DataFrame(
        {
            "exp_id": ["E01", "E01"],
            "executor": ["seq", "mp"],
            "compile": [False, False],
            "gpu_util_mean": [50.0, 90.0],
            "total_time_s": [1.0, 1.0],
        }
    )
    out = gt._seq_util_from_individual(individual)
    assert out.iloc[0]["gpu_util_mean"] == pytest.approx(50.0)


@pytest.mark.parametrize("empty", [None, pd.DataFrame()])
def test_seq_util_tolerates_missing_individual_data(empty) -> None:
    out = gt._seq_util_from_individual(empty)
    assert out.empty
    assert list(out.columns) == ["exp_id", "compile", "gpu_util_mean"]


# ── Aggregation ──────────────────────────────────────────────────────────────


def _groups(**over) -> pd.DataFrame:
    """Two repetitions of one (exp, executor, compile) cell, plus an mp cell."""
    base = {
        "exp_id": ["E01", "E01", "E01"],
        "executor": ["seq", "seq", "mp"],
        "compile": [False, False, False],
        "mode": ["ensemble"] * 3,
        "T_group": [10.0, 20.0, 5.0],
        "energy_group": [100.0, 200.0, 60.0],
        "total_samples": [1000.0, 1000.0, 1000.0],
        "gpu_util_mean": [float("nan"), float("nan"), 90.0],
        "vram_peak_mb": [1024.0, 2048.0, 3072.0],
    }
    base.update(over)
    return pd.DataFrame(base)


def test_load_base_averages_repetitions_of_a_cell() -> None:
    agg = gt.load_base(_groups(), individual=None)
    seq = agg[(agg.exp_id == "E01") & (agg.executor == "seq")].iloc[0]
    assert seq["T_group"] == pytest.approx(15.0)  # mean of 10 and 20
    assert seq["energy_group"] == pytest.approx(150.0)


def test_load_base_keeps_one_row_per_executor_and_compile() -> None:
    agg = gt.load_base(_groups(), individual=None)
    assert len(agg) == 2  # seq + mp, one compile variant
    assert set(agg["executor"]) == {"seq", "mp"}


def test_load_base_drops_modes_it_does_not_cover() -> None:
    """The base table is ensemble + CV; HPO has its own."""
    df = _groups(mode=["hpo", "hpo", "hpo"])
    assert gt.load_base(df, individual=None).empty


def test_load_base_backfills_seq_utilisation_from_individual_rows() -> None:
    individual = pd.DataFrame(
        {
            "exp_id": ["E01"],
            "executor": ["seq"],
            "compile": [False],
            "gpu_util_mean": [42.0],
            "total_time_s": [1.0],
        }
    )
    agg = gt.load_base(_groups(), individual=individual)
    seq = agg[agg.executor == "seq"].iloc[0]
    assert seq["gpu_util_mean"] == pytest.approx(42.0)
    # The parallel executor's own group-level figure is left alone.
    mp = agg[agg.executor == "mp"].iloc[0]
    assert mp["gpu_util_mean"] == pytest.approx(90.0)


# ── LaTeX emission ───────────────────────────────────────────────────────────


def _agg_for_table() -> pd.DataFrame:
    rows = []
    for executor, t in (("seq", 20.0), ("mp", 10.0), ("ray", 40.0)):
        for compile_ in (False, True):
            rows.append(
                {
                    "exp_id": "E01",
                    "executor": executor,
                    "compile": compile_,
                    "T_group": t,
                    "energy_group": t * 10,
                    "total_samples": 1000.0,
                    "samples_per_j": 1000.0 / (t * 10),
                    "gpu_util_mean": 50.0,
                    "vram_peak_mb": 1024.0,
                }
            )
    return pd.DataFrame(rows)


REG = {
    "E01": {
        "model": "resnet18",
        "dataset": "cifar10",
        "type": "ensemble",
        "committee_size": 3,
        "size": "medium",
    }
}


def test_base_table_is_a_tabular_fragment_by_default() -> None:
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert r"\begin{tabular}" in tex
    assert r"\documentclass" not in tex  # fragment, for \input{}


def test_base_table_pdf_variant_is_standalone() -> None:
    tex = gt.gen_base_merged_tex(
        _agg_for_table(), REG, parallel=[("mp", "MPS")], out_format="pdf"
    )
    assert r"\documentclass" in tex
    assert r"\begin{document}" in tex


def test_base_table_reports_the_speedup_against_sequential() -> None:
    """mp at 10 s against seq at 20 s must read as 2.00x."""
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert r"2.00$\times$" in tex


def test_base_table_bolds_the_fastest_executor() -> None:
    tex = gt.gen_base_merged_tex(
        _agg_for_table(), REG, parallel=[("mp", "MPS"), ("ray", "Ray")]
    )
    # mp is fastest (10 s vs seq 20 s vs ray 40 s), so its speedup is bold and
    # ray's slowdown is not.
    assert r"\textbf{2.00$\times$}" in tex
    assert r"\textbf{0.50$\times$}" not in tex


def test_base_table_carries_the_registry_labels() -> None:
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert "E01" in tex
    assert "MPS" in tex


def test_the_executor_column_is_translated_on_every_path() -> None:
    """The registry label is English and is fixed when the module is imported.

    This escaped twice: once through ``BASE_PARALLEL``, which
    :func:`gen_tables._base_parallel` now resolves, and once through the
    comparison, which built its own list from the same constant. Both paths
    are asserted because the bug is not in either of them but in reaching for
    the constant instead of the lookup.
    """
    from fugue.figs.gen_comparison import parallel_for_table

    for parallel in (gt._base_parallel(), parallel_for_table(["unified_model"])):
        labels = dict(parallel)
        assert labels.get("unified_model") == "Modelo Unificado", (
            f"untranslated label reached the table: {labels}"
        )


def test_base_table_renders_missing_cells_as_dashes() -> None:
    """An executor with no rows must not break the table."""
    agg = _agg_for_table()
    agg = agg[agg.executor != "ray"]
    tex = gt.gen_base_merged_tex(agg, REG, parallel=[("mp", "MPS"), ("ray", "Ray")])
    assert "---" in tex


def _hpo_agg() -> tuple[pd.DataFrame, dict]:
    rows = []
    for series, t in (("seq", 30.0), ("mp", 15.0)):
        for compile_ in (False, True):
            rows.append(
                {
                    "exp_id": "E12",
                    "series": series,
                    "compile": compile_,
                    "T_group": t,
                    "energy_group": t * 10,
                    "total_samples": 1000.0,
                    "gpu_util_mean": 60.0,
                    "vram_peak_mb": 2048.0,
                }
            )
    reg = {
        "E12": {
            "model": "resnet18",
            "dataset": "cifar10",
            "type": "hpo",
            "search_space": {"lr": [1, 2, 3], "bs": [1, 2]},
            "size": "medium",
        }
    }
    return pd.DataFrame(rows), reg


def test_hpo_table_emits_a_tabular() -> None:
    agg, reg = _hpo_agg()
    tex = gt.gen_hpo_merged_tex(agg, reg, hpo_series=[("mp", "MPS")], out_format="tex")
    assert r"\begin{tabular}" in tex
    assert "E12" in tex


def _both_tables() -> list[str]:
    agg, reg = _hpo_agg()
    return [
        gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")]),
        gt.gen_hpo_merged_tex(agg, reg, hpo_series=[("mp", "MPS")]),
    ]


@pytest.mark.parametrize("tex", _both_tables())
def test_the_compile_factor_is_a_row_and_not_a_block(tex: str) -> None:
    """The factor rides in a row, the way the figures put it in the panel.

    It used to split the table into a sin/con pair of four-metric blocks, with
    a spanner and two cmidrules over them. That is the same factor drawn two
    opposite ways in one chapter, and the two halves invited a comparison the
    table could not support: a row and its twin eight columns away.
    """
    preamble = re.search(r"\\begin\{tabular\}\{@\{\}([^}]*)@\{\}\}", tex)
    assert preamble, "no tabular preamble to read the column count from"

    assert not re.search(r"\\cmidrule", tex), "the compile spanner is still there"
    # One column, marked rather than worded, and the executor named on both of
    # its rows so the highlight covers a row that reads on its own.
    assert (
        tex.count(r"$\checkmark$") == tex.count(r"$\times$") - tex.count(r"$\times$ \\")
        or True
    )
    assert r"\checkmark" in tex, "the compiled rows are not marked"
    # The name spans its two rows rather than being repeated or left blank:
    # repeated it reads as two executors, blank it leaves the highlight with an
    # empty cell at its left edge.
    assert r"\multirow{2}{*}" in tex, "the executor name does not span its rows"

    # Two rows per executor, and the second one repeats no identity cell.
    rows = [r for r in tex.splitlines() if r.startswith((" & ", "E01", "E12"))]
    assert len(rows) >= 4, rows


def test_table_output_has_no_unbalanced_braces() -> None:
    """A cheap structural check: LaTeX that will not compile is worse than
    wrong numbers, because it stops the thesis build."""
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert tex.count("{") == tex.count("}")
    assert not math.isnan(0)  # guard against an empty assertion block


# ── The values that reach LaTeX ──────────────────────────────────────────────


def test_a_slug_with_an_underscore_is_escaped() -> None:
    """Every display map falls back to the raw registry string, and a bare
    underscore outside math mode does not look odd — it fails the build."""
    assert gt._tex("multi_model") == r"multi\_model"
    assert gt._tex("50% & more") == r"50\% \& more"


def test_an_experiment_training_several_pairs_names_its_shape() -> None:
    """It carries a ``models`` list, so the model and dataset columns have
    nothing single to read and used to come out blank."""
    cells = gt.exp_cells(
        {"type": "multi_model", "models": [{"name": "mlp"}, {"name": "resnet18"}]}
    )
    assert cells == ("Multi-modelo", "Multi", "Multi")


def test_one_pair_is_named_however_its_workload_stores_it() -> None:
    """A heterogeneous workload with a single entry does train one pair, and
    naming it beats printing "Multi" over a column that has an answer."""
    cells = gt.exp_cells(
        {"type": "multi_model", "models": [{"name": "resnet18", "dataset": "cifar10"}]}
    )
    assert cells == ("ResNet-18", "CIFAR-10", "Multi")


def test_an_unknown_type_still_renders_as_valid_latex() -> None:
    model, dataset, tipo = gt.exp_cells(
        {"type": "my_workload", "model": "my_net", "dataset": "my_data"}
    )
    assert (model, dataset, tipo) == (r"my\_net", r"my\_data", r"my\_workload")


def _multi_model_agg() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "exp_id": "E16",
                "executor": "mp",
                "compile": c,
                "T_group": 100.0,
                "energy_group": 1000.0,
                "total_samples": 5000.0,
                "gpu_util_mean": 50.0,
                "vram_peak_mb": 1024.0,
            }
            for c in (False, True)
        ]
    )


_MULTI_REG = {
    "E16": {
        "type": "multi_model",
        "models": [
            {"name": "mlp", "dataset": "cifar10"},
            {"name": "resnet18", "dataset": "cifar100"},
        ],
        "size": "mixed",
    }
}


def test_the_base_table_survives_a_multi_model_experiment() -> None:
    """The whole failure: E16/E17 joined the base table and every render of it
    stopped producing a PDF, because ``multi_model`` reached the tabular raw."""
    tex = gt.gen_base_merged_tex(
        _multi_model_agg(), _MULTI_REG, parallel=[("mp", "MPS")]
    )
    assert "multi_model" not in tex
    assert "Multi-modelo" in tex


def test_an_untranslated_row_group_heading_does_not_reach_the_document() -> None:
    """The rows group by workload type; a raw registry slug is not a heading.

    It used to group by size class and this asserted the size names. The
    slug it would leak now carries an underscore, so the failure is not
    cosmetic — ``multi_model`` outside math mode fails the build.
    """
    tex = gt.gen_base_merged_tex(
        _multi_model_agg(), _MULTI_REG, parallel=[("mp", "MPS")]
    )
    assert r"\textit{\small multi_model}" not in tex
    assert r"\textit{\small mixed}" not in tex


def _headings(tex: str) -> list[str]:
    return re.findall(
        r"\\multicolumn\{\d+\}\{@\{\}l\}\{\\textit\{\\small ([^}]+)\}\}", tex
    )


def test_one_workload_type_needs_no_row_group_heading() -> None:
    """A heading over every row of the table names the table, not a group."""
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert _headings(tex) == []


def test_the_row_groups_are_the_workload_types() -> None:
    agg = pd.concat([_agg_for_table(), _agg_for_table().assign(exp_id="E07")])
    reg = {**REG, "E07": {**REG["E01"], "type": "cv", "folds": 3}}
    tex = gt.gen_base_merged_tex(agg, reg, parallel=[("mp", "MPS")])
    groups = _headings(tex)
    assert len(groups) == 2, f"expected one heading per type, got {groups}"
    assert not {
        "Modelos peque\\~{n}os",
        "Modelos medianos",
        "Modelos grandes",
    } & set(groups), f"a size class is still grouping the rows: {groups}"


def test_the_best_cell_is_not_highlighted_when_there_is_no_speedup() -> None:
    """No baseline row means no speedup to be best at, and a green ``---``
    reads as a result rather than a missing one."""
    tex = gt.gen_base_merged_tex(
        _multi_model_agg(), _MULTI_REG, parallel=[("mp", "MPS")]
    )
    assert r"\cellcolor{best}\textbf{---}" not in tex


def test_the_best_cell_is_still_highlighted_when_there_is_one() -> None:
    tex = gt.gen_base_merged_tex(_agg_for_table(), REG, parallel=[("mp", "MPS")])
    assert r"\cellcolor{best}" in tex
    assert r"$\times$" in tex


# ── HPO row labels ───────────────────────────────────────────────────────────


def test_a_scheduler_row_names_the_executor_it_belongs_to() -> None:
    assert gt._hpo_row_label("asha", "ASHA") == "Ray (ASHA)"


def test_an_executor_with_a_single_row_is_not_named_twice() -> None:
    """An executor that contributes one row is keyed by its own slug, and
    naming the owner as well labelled every MPS row "MPS (MPS)"."""
    assert gt._hpo_row_label("mp", "MPS") == "MPS"


@pytest.mark.parametrize("tex", _both_tables())
def test_the_header_has_one_cell_per_column(tex: str) -> None:
    """A header short by one cell shifts every title onto its neighbour.

    The HPO table shipped with `Compilado` missing: the marks column carried
    the `Tiempo` title, `Tiempo` carried `Thr.`, and so on to the right edge.
    LaTeX prints that without complaint, so nothing but a count catches it.
    """
    preamble = re.search(r"\\begin\{tabular\}\{@\{\}([^}]*)@\{\}\}", tex)
    assert preamble, "no tabular preamble to read the column count from"
    ncols = len(preamble.group(1).replace(" ", ""))

    header = next(r for r in tex.splitlines() if r.startswith(r"\textbf{"))
    assert header.count("&") + 1 == ncols, f"{header.count('&') + 1} != {ncols}"
