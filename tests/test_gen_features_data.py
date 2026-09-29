"""Tests for figs.gen_features: the declared sweep, and the rows it draws from.

The ladder (A → B → C/C+FL and B → D → D+FL) is selected by matching the exact
``features`` string each run recorded. A mismatch there does not raise: the row
silently drops out and the figure shows a gap, or worse, a neighbouring
config's number.

The other half is the topology. Everything the figure draws — where a bar
goes, which line a rung is on, what connector the table prints beside it —
used to be written out positionally against a six-rung sweep, so a fifth rung
was an ``IndexError`` and a seventh was dropped in silence. It is now read off
the declaration, and these check that reading against the ladder that exists
and against ladders that do not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fugue.core.executors.features import Rung, Sweep
from fugue.core.executors.unified_features import ABLATION
from fugue.figs.gen_features import (
    Declaration,
    Ladder,
    Layout,
    _build_agg,
    _exp_cells,
    _families,
    _get_metric,
    _get_throughput,
    _marker,
    family_of,
    footnotes,
    load_sweep,
    sweep_experiments,
    tree_prefix,
)
from fugue.figs.gen_tables import load_registry

DECL = Declaration.of("ablation")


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


# ── The sweep is resolved by name, not by module ─────────────────────────────


def test_the_sweep_is_found_through_whoever_declared_it() -> None:
    """Nothing here names the unified model: the comparison's slug is the
    sweep's name, and the registry says which executor owns it."""
    assert DECL.executor == "unified_model"
    assert DECL.name == "ablation"
    assert DECL.labels == [rung.name for rung in ABLATION.rungs]


def test_a_sweep_nobody_declares_says_so() -> None:
    with pytest.raises(ValueError, match="no registered executor declares"):
        Declaration.of("not-a-sweep")


# ── Row selection ────────────────────────────────────────────────────────────


def test_only_rows_with_features_are_swept_rows() -> None:
    out = load_sweep(DECL, _rows(exp_id=["E16"] * 3 + ["E02"]))
    assert "" not in set(out["features"])
    assert len(out) == 3


def test_any_swept_experiment_counts_no_matter_its_id() -> None:
    """Being swept is what makes an experiment part of the figure, not being
    one of six hardcoded ids: somebody else's sweep of their own experiment
    used to draw nothing and say nothing. E02 here is an ``mp`` row, which
    carries a signature in this frame and still is not this sweep."""
    df = _rows(exp_id=["E42", "E42", "E01", "E02"], features=["vf:0,s:0,fl:0"] * 4)
    out = load_sweep(DECL, df)
    assert set(out["exp_id"]) == {"E42", "E01"}


def test_a_production_run_is_not_a_sweep() -> None:
    """Every unified-model run records a signature, sweep or not, and a
    campaign run with and without --compile records exactly the C+FL and D+FL
    ones. Reading that as a sweep turns the whole campaign into a
    17-experiment 'study' with four of six rungs empty. The first rung is what
    only a sweep produces."""
    df = _rows(
        exp_id=["E02", "E02", "E03", "E03"],
        compile=[False, True, False, True],
        features=["vf:1,s:1,fl:1", "vf:1,s:0,fl:1"] * 2,
    )
    assert sweep_experiments(DECL, df) == []
    assert load_sweep(DECL, df).empty


def test_experiments_can_still_be_restricted_explicitly() -> None:
    df = _rows(exp_id=["E16", "E16", "E01", "E02"], features=["vf:0,s:0,fl:0"] * 4)
    out = load_sweep(DECL, df, experiments=["E16"])
    assert set(out["exp_id"]) == {"E16"}


def test_legacy_batch_rr_token_is_stripped() -> None:
    """Old rows carry a ``,br:0`` the current config strings do not have; left
    in place, every legacy run would fail to match and vanish from the figure."""
    df = _rows(
        exp_id=["E16"] * 4,
        features=["vf:1,s:0,fl:0,br:0", "vf:1,s:1,fl:1,br:1", "vf:0,s:0,fl:0", ""],
    )
    out = load_sweep(DECL, df)
    assert "vf:1,s:0,fl:0" in set(out["features"])
    assert "vf:1,s:1,fl:1" in set(out["features"])
    assert not any("br:" in f for f in out["features"])


def test_gpu_filter_is_applied() -> None:
    df = _rows()
    df.loc[0, "gpu_name"] = "Tesla T4"
    out = load_sweep(DECL, df, gpu_filter="NVIDIA L4")
    assert set(out["gpu_name"]) == {"NVIDIA L4"}


def test_missing_features_column_yields_nothing() -> None:
    df = _rows().drop(columns=["features"])
    assert load_sweep(DECL, df).empty


# ── The order the experiments are drawn in ───────────────────────────────────

#: El orden que imprime la tabla: por identificador, como las otras cuatro del
#: documento. Ordenaba por familia y clase de tamaño, y eso se explicaba solo
#: mientras la tabla rotulaba las familias; sin esos rótulos quedaba una
#: secuencia sin motivo visible.
_EXPECTED_ORDER = ["E01", "E06", "E12", "E15", "E16", "E17"]


def test_the_order_is_by_identifier() -> None:
    """Las familias quedan contiguas igual, de modo que cada fila de la grilla
    sigue teniendo al lado los dos experimentos que se comparan entre sí."""
    df = _rows(
        exp_id=_EXPECTED_ORDER[::-1],
        executor=["unified_model"] * 6,
        compile=[False] * 6,
        features=["vf:0,s:0,fl:0"] * 6,
        throughput_group=[1.0] * 6,
        T_group=[1.0] * 6,
        gpu_util_mean=[1.0] * 6,
        vram_peak_mb=[1.0] * 6,
        gpu_name=["NVIDIA L4"] * 6,
    )
    assert sweep_experiments(DECL, df) == _EXPECTED_ORDER


def test_the_families_are_what_the_workload_shares() -> None:
    """Not a list of ids: several pairs is heterogeneous however the workload
    stores them, a hyperparameter sweep shares the architecture but not the
    shape of every job, and a committee shares both."""
    reg = load_registry()
    assert family_of(reg["E16"]) == "family_heterogeneous"
    assert family_of(reg["E15"]) == "family_struct_homog"
    assert family_of(reg["E01"]) == "family_pure_homog"
    assert family_of({"type": "something-else"}) == "family_other"


def test_an_unknown_experiment_still_lands_somewhere() -> None:
    df = _rows(exp_id=["E99"] * 4, features=["vf:0,s:0,fl:0"] * 4)
    assert sweep_experiments(DECL, df) == ["E99"]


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
    cell = agg[("E16", False, "vf:1,s:0,fl:0")]
    assert cell["throughput_group"] == pytest.approx(200.0)
    assert cell["vram_peak_mb"] == pytest.approx(1500.0)


def test_lookup_matches_the_exact_config_of_the_ladder() -> None:
    """Config 0 is the baseline (vf:0,s:0,fl:0); config 1 adds vmap."""
    agg = _build_agg(load_sweep(DECL, _rows()))
    assert _get_throughput(agg, DECL, "E16", 0) == pytest.approx(100.0)
    assert _get_throughput(agg, DECL, "E16", 1) == pytest.approx(200.0)


def test_lookup_of_a_config_that_never_ran_is_nan() -> None:
    """A gap must read as missing, not silently borrow another config's number."""
    agg = _build_agg(load_sweep(DECL, _rows()))
    value = _get_throughput(agg, DECL, "E16", len(DECL.configs) - 1)
    assert np.isnan(value)


def test_lookup_of_an_absent_experiment_is_nan() -> None:
    agg = _build_agg(load_sweep(DECL, _rows()))
    assert np.isnan(_get_metric(agg, DECL, "E17", 0, "T_group"))


def test_the_ladder_configs_are_unique_and_ordered() -> None:
    """A duplicated (compile, features) pair would make two rungs read the same."""
    assert len(set(DECL.configs)) == len(DECL.configs)
    assert DECL.configs[0] == (False, "vf:0,s:0,fl:0")  # A, the baseline


def test_compile_and_streams_are_mutually_exclusive_in_the_ladder() -> None:
    """CUDA Graph capture rejects user-created streams, so no rung may set both."""
    for compile_, features in DECL.configs:
        if compile_:
            assert "s:0" in features


# ── What the figures call the rungs ──────────────────────────────────────────


def test_the_labels_are_the_rungs_own_names() -> None:
    """They were six strings in ``figs``, positional against the sweep.

    Rename a rung there and the figures kept printing the old word; add one and
    it was drawn under its predecessor's name, because ``zip`` stops at the
    shorter list. The executor that declares the ladder declares what to call
    each step of it.
    """
    assert DECL.labels == [rung.name for rung in DECL.rungs]
    assert len(DECL.labels) == len(DECL.configs)


def test_a_rung_that_declares_no_short_name_falls_back_to_its_id() -> None:
    """A plugin's sweep is not required to think about figures."""
    assert Rung("C+FL: +streams +fused_loss", False, ()).name == "C+FL"
    assert Rung("C+FL: +streams +fused_loss", False, (), short="fl").name == "fl"


# ── The ladder is a tree ─────────────────────────────────────────────────────


def test_the_declared_ladder_reads_as_the_tree_it_documents() -> None:
    """A rung extends the fullest earlier rung that is a subset of it, and on
    a tie the one that already compiles the way it does — which is what hangs
    D+FL off D and not off B."""
    ladder = Ladder.of(ABLATION)
    assert ladder.parent == (None, 0, 1, 2, 1, 4)
    assert [ladder.depth(i) for i in range(6)] == [0, 1, 2, 3, 2, 3]
    assert [ladder.is_last(i) for i in range(6)] == [
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    assert ladder.leaves() == [3, 5]


def test_the_branches_are_numbered_off_the_fork() -> None:
    """Trunk, streams, compile — without asking what a stream is."""
    ladder = Ladder.of(ABLATION)
    assert [ladder.branch(i) for i in range(6)] == [0, 0, 1, 1, 2, 2]
    assert ladder.fork == 1


def test_the_connectors_are_the_ones_the_table_printed() -> None:
    """The list this replaces, kept as the thing to reproduce: six literal
    strings indexed by rung, so a seventh rung was an IndexError."""
    ladder = Ladder.of(ABLATION)
    assert [tree_prefix(ladder, i) for i in range(6)] == [
        "",
        r"\tcorner ",
        r"\hspace{1.0em}\ttee ",
        r"\hspace{1.0em}\tvbar\hspace{1.0em}\tcorner ",
        r"\hspace{1.0em}\tcorner ",
        r"\hspace{2.0em}\tcorner ",
    ]


def _sweep(*rungs: Rung) -> Sweep:
    return Sweep(name="invented", help="", rungs=rungs)


def test_a_shorter_ladder_is_not_an_index_error() -> None:
    """Three rungs, one branch. Five used to raise and seven used to lose two."""
    ladder = Ladder.of(
        _sweep(
            Rung("A", False, ()),
            Rung("B", False, ("x",)),
            Rung("C", False, ("x", "y")),
        )
    )
    assert ladder.parent == (None, 0, 1)
    assert [ladder.branch(i) for i in range(3)] == [0, 0, 0]
    assert [tree_prefix(ladder, i) for i in range(3)] == [
        "",
        r"\tcorner ",
        r"\hspace{1.0em}\tcorner ",
    ]
    assert len(Layout.of(ladder).positions) == 3
    assert Layout.of(ladder).separators == ()


def test_a_longer_ladder_draws_every_rung() -> None:
    """Eight rungs over three branches: every one of them gets a position, a
    colour, a connector and a place on the tree."""
    ladder = Ladder.of(
        _sweep(
            Rung("A", False, ()),
            Rung("B", False, ("x",)),
            Rung("C", False, ("x", "s")),
            Rung("C+", False, ("x", "s", "f")),
            Rung("D", True, ("x",)),
            Rung("D+", True, ("x", "f")),
            Rung("E", False, ("x", "z")),
            Rung("E+", False, ("x", "z", "f")),
        )
    )
    layout = Layout.of(ladder)
    assert len(layout.positions) == len(layout.colours) == 8
    assert [ladder.branch(i) for i in range(8)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert len(layout.separators) == 3
    assert all(tree_prefix(ladder, i) for i in range(1, 8))
    # Every branch its own hue: two drawn the same colour, at the same x and
    # on the same side of the line, would be one line as far as a reader is
    # concerned.
    heads = [next(i for i in range(8) if ladder.branch(i) == b) for b in (1, 2, 3)]
    assert len({layout.colours[i] for i in heads}) == 3


def test_the_ladder_lays_itself_out_from_the_branches() -> None:
    """Positions, colours and separators all follow from what a rung declares.

    Bars a step apart inside a branch, a wider gap between branches, and a
    separator at the midpoint of each gap: the three of them used to be
    literals — ``[0, 0.7, 1.8, 2.5, 3.6, 4.3]``, six hex colours and
    ``1.25``/``3.05`` — aligned to the sweep by hand.
    """
    ladder, layout = DECL.ladder, DECL.layout
    assert len(layout.positions) == len(ladder.rungs) == len(layout.colours)
    assert list(layout.positions) == pytest.approx([0.0, 0.7, 1.8, 2.5, 3.6, 4.3])
    assert list(layout.separators) == pytest.approx([1.25, 3.05])
    # El tronco va de pálido a oscuro porque sus dos peldaños son barras y
    # hay que distinguirlas. Las dos ramas que la tesina dibuja en TikZ van
    # planas: allá el terminal dejó de marcarse aparte, y una rampa acá lo
    # volvía a separar.
    trunk = [c for i, c in enumerate(layout.colours) if ladder.branch(i) == 0]
    assert len(set(trunk)) == len(trunk)
    for branch in (1, 2):
        shades = [
            colour
            for i, colour in enumerate(layout.colours)
            if ladder.branch(i) == branch
        ]
        assert len(set(shades)) == 1


def test_the_trunk_is_drawn_in_its_dark_end() -> None:
    """Its pale end is sized to be the first of two bars; as a line it
    disappears into the grid. Every other rung keeps its own bar's shade."""
    layout = DECL.layout
    assert layout.line_colours[0] == layout.colours[1]
    assert layout.line_colours[1] == layout.colours[1]
    for i in (2, 3, 4, 5):
        assert layout.line_colours[i] == layout.colours[i]


# ── The footnotes ────────────────────────────────────────────────────────────


def test_the_footnotes_are_derived_from_what_the_experiment_trains() -> None:
    reg = load_registry()
    marks = footnotes(reg, ["E16", "E17"])
    assert marks["E16"][0] == r"$^\dag$"
    assert marks["E16"][1] == (
        r"$^\dag$ LeNet/MNIST $+$ ResNet-18/CIFAR-10 $+$ ResNet-50/CIFAR-100."
    )
    assert marks["E17"][0] == r"$^\ddag$"
    assert marks["E17"][1] == (
        r"$^\ddag$ Transformer/WikiText $+$ XLM-R/SST-2 $+$ VGG16-CBAM/Imagenette."
    )


def test_only_the_experiments_in_the_table_get_a_footnote() -> None:
    """They used to be emitted all of them, always: a campaign of somebody
    else's experiments printed this campaign's models under a table that
    contains none of them. It is the one place here that produced a wrong PDF
    instead of an exception."""
    reg = load_registry()
    assert footnotes(reg, ["E01", "E06"]) == {}
    assert set(footnotes(reg, ["E17"])) == {"E17"}
    # The marker is handed out by position in the table, not by id.
    assert footnotes(reg, ["E17"])["E17"][0] == r"$^\dag$"


# ── Ladders this campaign does not have ──────────────────────────────────────


def test_a_branch_of_three_keeps_one_tone() -> None:
    """Las dos ramas que el documento también dibuja van planas, de largo
    cualquiera: el TikZ de al lado no marca el terminal y una rampa acá
    descalzaba las dos figuras."""
    ladder = Ladder.of(
        _sweep(
            Rung("A", False, ()),
            Rung("B", False, ("x",)),
            Rung("C", False, ("x", "s")),
            Rung("C+", False, ("x", "s", "f")),
            Rung("C++", False, ("x", "s", "f", "g")),
            Rung("D", True, ("x",)),
        )
    )
    colours = Layout.of(ladder).colours
    branch = [c for i, c in enumerate(colours) if ladder.branch(i) == 1]
    assert len(branch) == 3
    assert set(branch) == {"#7373FF"}


def test_a_branch_of_two_is_the_declared_tone_exactly() -> None:
    """Los valores que la tesina espeja en su preámbulo: el tronco con sus dos
    extremos, y un solo tono por rama."""
    assert DECL.layout.colours == (
        "#AAAAAA",
        "#555555",
        "#7373FF",
        "#7373FF",
        "#008000",
        "#008000",
    )


def test_branches_declared_out_of_order_stay_inside_the_frame() -> None:
    """The panel is framed on the extremes, not on the first and last rung:
    a sweep that interleaves its branches has its widest bar in the middle of
    the list, and framing on the ends dropped whole branches off the figure."""
    ladder = Ladder.of(
        _sweep(
            Rung("A", False, ()),
            Rung("B", False, ("x",)),
            Rung("C", False, ("x", "s")),
            Rung("D", True, ("x",)),
            Rung("D+", True, ("x", "f")),
            Rung("C+", False, ("x", "s", "f")),
        )
    )
    positions = Layout.of(ladder).positions
    assert positions[-1] < max(positions)


# ── The footnote marks ───────────────────────────────────────────────────────


def test_the_marks_do_not_wrap_onto_each_other() -> None:
    """A fifth multi-pair experiment used to be handed the first one's mark, so
    two rows pointed at each other's footnote."""
    marks = [_marker(i) for i in range(6)]
    assert marks[:4] == [r"$^\dag$", r"$^\ddag$", r"$^\S$", r"$^\P$"]
    assert len(set(marks)) == len(marks)
    # Repeated marks take braces or only the first token is the superscript.
    assert marks[4] == r"$^{\dag\dag}$"


# ── Grouping does not depend on the order it is handed ───────────────────────


def test_a_family_is_one_group_however_the_list_is_ordered() -> None:
    """``gen_sweep_table`` takes an experiment list from its caller too, and
    grouping by adjacency printed one sub-heading twice."""
    reg = load_registry()
    grouped = _families(["E16", "E01", "E17"], reg)
    assert grouped == [
        ("family_heterogeneous", ["E16", "E17"]),
        ("family_pure_homog", ["E01"]),
    ]


# ── Rows belong to the executor that declared the sweep ──────────────────────


def test_another_executors_runs_are_not_averaged_in() -> None:
    """A signature is not enough on its own: two executors that share a feature
    key write the same string, and their runs would land in one cell."""
    df = _rows(
        exp_id=["E16"] * 4,
        executor=["unified_model", "unified_model", "impostor", "impostor"],
        features=["vf:0,s:0,fl:0", "vf:1,s:0,fl:0"] * 2,
    )
    out = load_sweep(DECL, df)
    assert set(out["executor"]) == {"unified_model"}
    agg = _build_agg(out)
    assert _get_throughput(agg, DECL, "E16", 0) == pytest.approx(100.0)


def test_a_sweep_of_somebody_elses_executor_is_not_this_one() -> None:
    """Only the impostor ran the first rung, so nothing here was swept."""
    df = _rows(
        exp_id=["E16"] * 4,
        executor=["impostor"] * 4,
        features=["vf:0,s:0,fl:0"] * 4,
    )
    assert sweep_experiments(DECL, df) == []


def test_results_without_an_executor_column_exclude_nobody() -> None:
    df = _rows(features=["vf:0,s:0,fl:0"] * 4).drop(columns=["executor"])
    assert sweep_experiments(DECL, df) == ["E01", "E02", "E16"]


# ── An experiment the registry does not know ─────────────────────────────────


def test_an_unregistered_experiment_keeps_the_placeholder() -> None:
    """Three blank cells in a six-column row read as a rendering fault; the
    code this replaces printed ``---``."""
    assert _exp_cells({}, "E99", "") == ("---", "---", "---", "---")
