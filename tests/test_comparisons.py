"""What ``fugue plots`` can draw, and who decides.

The driver used to name its four comparisons in an if-chain, each with a call
signature of its own and a ``--<name>-gpu`` flag written out by hand. Worse,
the ablation's row filter lived there, so the generic entry point knew what a
``features`` signature was — and a fifth comparison meant editing the
parser, the chain and the filter block.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fugue.core.executors import ExecutorSpec
from fugue.core.executors.features import Feature, FeatureSet, Rung, Sweep
from fugue.figs import comparisons as cmp
from fugue.figs.gen_all_plots import build_parser


def _groups() -> pd.DataFrame:
    """Results shaped like the real ones: the campaign on a T4, and the
    ablation of E16 on an L4 — the same experiment on two cards."""
    return pd.DataFrame(
        {
            "exp_id": ["E01", "E01", "E12", "E16", "E16", "E16"],
            "mode": [
                "ensemble",
                "ensemble",
                "hpo",
                "multi_model",
                "multi_model",
                "multi_model",
            ],
            "executor": ["seq", "mp", "ray", "seq", "unified_model", "unified_model"],
            "compile": [False, False, False, False, False, False],
            "features": ["", "", "", "", "vf:0,s:0,fl:0", "vf:1,s:1,fl:1"],
            "gpu_name": [
                "Tesla T4",
                "Tesla T4",
                "Tesla T4",
                "Tesla T4",
                "NVIDIA L4",
                "NVIDIA L4",
            ],
        }
    )


# ── The registry ─────────────────────────────────────────────────────────────


def test_every_comparison_is_registered() -> None:
    """What is drawn is decided by the rows, not by a flag on the registration:
    ``--comparison all`` offers all of them and the ones without data drop out."""
    assert set(cmp.comparison_slugs()) == {
        "base",
        "hpo",
        "workload",
        "interaction",
        "quality",
        "ablation",
        "tradeoffs",
    }


def test_a_slug_cannot_be_registered_twice() -> None:
    with pytest.raises(ValueError, match="already registered"):
        cmp.register_comparison(cmp.Comparison(slug="base", help="clash"))


def test_an_unknown_comparison_names_what_exists() -> None:
    with pytest.raises(ValueError, match="unknown comparison"):
        cmp.get_comparison("nope")


# ── Each comparison owns its rows ────────────────────────────────────────────


def test_the_ablation_selects_its_own_rows() -> None:
    """The rows with a feature signature, not every row of those experiments:
    the same experiments also ran under seq/mp/ray, often on another card, and
    counting those picks the wrong GPU and filters the study away."""
    mask = cmp.get_comparison("ablation").rows(_groups())
    assert mask.tolist() == [False, False, False, False, True, True]


def test_the_base_comparison_selects_the_non_hpo_runs() -> None:
    mask = cmp.get_comparison("base").rows(_groups())
    assert mask.tolist() == [True, True, False, True, True, True]


def test_the_hpo_comparison_selects_the_sweeps() -> None:
    mask = cmp.get_comparison("hpo").rows(_groups())
    assert mask.tolist() == [False, False, True, False, False, False]


def test_a_comparison_without_a_filter_draws_from_everything() -> None:
    """``quality`` asks about a column every run has, so it filters nothing."""
    mask = cmp.get_comparison("quality").rows(_groups())
    assert mask.all()


def test_the_ablation_survives_results_that_have_no_signature_column() -> None:
    df = _groups().drop(columns=["features"])
    assert not cmp.get_comparison("ablation").rows(df).any()


# ── The flags come from the registry ─────────────────────────────────────────


def test_every_comparison_gets_its_own_gpu_flag() -> None:
    args = build_parser().parse_args(
        ["--ablation-gpu", "NVIDIA L4", "--base-gpu", "Tesla T4"]
    )
    assert args.ablation_gpu == "NVIDIA L4"
    assert args.base_gpu == "Tesla T4"
    assert args.quality_gpu == "auto"  # nobody had to write this one out


def test_only_executor_comparisons_offer_an_executor_flag() -> None:
    """``--ablation-executors`` existed and was documented as unused."""
    args = build_parser().parse_args([])
    assert args.base_executors is None
    assert not hasattr(args, "ablation_executors")


def test_the_comparison_choices_are_the_registered_ones() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--comparison", "not-a-comparison"])


# ── Resolving what to draw ───────────────────────────────────────────────────


def test_auto_resolves_the_gpu_against_that_comparison_s_rows() -> None:
    """The ablation ran on the L4 while everything else ran on the T4; asking
    the majority over all rows would filter the whole study away."""
    from fugue.figs.plotter import resolve_gpu_filter

    df = _groups()
    for slug, expected in (("ablation", "NVIDIA L4"), ("base", "Tesla T4")):
        spec = cmp.get_comparison(slug)
        assert resolve_gpu_filter(df, "auto", spec.rows(df), label=slug) == expected


def test_a_comparison_can_still_be_narrowed_by_name(
    capsys, tmp_path, monkeypatch
) -> None:
    from fugue.figs import gen_all_plots

    monkeypatch.setattr(
        gen_all_plots, "load_data", lambda _: (_groups(), pd.DataFrame())
    )
    drawn: list[str] = []
    for spec in cmp.comparisons():
        monkeypatch.setattr(
            spec.__class__,
            "generate",
            lambda self, ctx: drawn.append(self.slug),
            raising=False,
        )
    gen_all_plots.main(["--out-dir", str(tmp_path), "--comparison", "base"])
    assert drawn == ["base"]
    assert "ablation (not asked for)" in capsys.readouterr().out


def test_a_comparison_without_rows_is_skipped_and_says_so(
    capsys, tmp_path, monkeypatch
) -> None:
    """The lab that never ran a sweep gets no ablation figures, and is told why
    rather than left to notice the missing directory."""
    from fugue.figs import gen_all_plots

    no_sweep = _groups()
    no_sweep = no_sweep[no_sweep["features"] != "vf:0,s:0,fl:0"]
    monkeypatch.setattr(
        gen_all_plots, "load_data", lambda _: (no_sweep, pd.DataFrame())
    )
    drawn: list[str] = []
    for spec in cmp.comparisons():
        monkeypatch.setattr(
            spec.__class__,
            "generate",
            lambda self, ctx: drawn.append(self.slug),
            raising=False,
        )
    gen_all_plots.main(["--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "ablation" not in drawn
    assert "ablation (no rows in these results)" in out
    assert "Drawn   :" in out


# ── A comparison per declared sweep ──────────────────────────────────────────


def _declaring(slug: str, sweep_name: str) -> ExecutorSpec:
    """An executor that declares one sweep of two rungs, and nothing else."""
    return ExecutorSpec(
        slug=slug,
        label=slug.title(),
        features_target=FeatureSet(
            features=(Feature(name="wide", flag=f"--{slug}-wide", key="w", help=""),),
            sweeps=(
                Sweep(
                    name=sweep_name,
                    help="one cell per width",
                    rungs=(
                        Rung("A: narrow", False, ()),
                        Rung("B: +wide", False, ("wide",)),
                    ),
                ),
            ),
        ),
    )


def _context() -> cmp.Context:
    return cmp.Context(
        groups=pd.DataFrame(), individual=pd.DataFrame(), out_dir=Path(".")
    )


def _restoring(before: set[str]) -> None:
    for slug in set(cmp.comparison_slugs()) - before:
        del cmp._REGISTRY[slug]


def test_a_second_executors_sweep_draws_itself() -> None:
    """The ablation is not a special case: whoever declares a sweep gets the
    figure, with its own slug, and nobody edits ``comparisons.py`` to say so."""
    before = set(cmp.comparison_slugs())
    try:
        cmp.register_sweep_comparisons([_declaring("widener", "widening")])
        drawn = cmp.get_comparison("widening")
        assert drawn.params == (("sweep", "widening"),)
        assert not drawn.selectable_executors
        assert drawn.help == "one cell per width"
        # And the one that was there keeps its own.
        assert cmp.get_comparison("ablation").params == (("sweep", "ablation"),)
    finally:
        _restoring(before)


def test_two_executors_cannot_declare_the_same_sweep() -> None:
    """Two figures fighting over ``table_<name>.tex``, which is a ValueError
    and not a race to write it."""
    before = set(cmp.comparison_slugs())
    try:
        with pytest.raises(ValueError, match="already registered"):
            cmp.register_sweep_comparisons([_declaring("clashing", "ablation")])
    finally:
        _restoring(before)


def test_the_sweep_reaches_both_of_its_targets() -> None:
    """``params`` is the only thing a looped registration adds, and it is what
    tells one shared drawing function which sweep it is drawing."""
    seen: dict[str, str] = {}
    spec = cmp.Comparison(
        slug="probe",
        help="",
        target=lambda ctx, sweep: seen.update(generate=sweep),
        rows_target=lambda groups, sweep: (
            seen.update(rows=sweep) or pd.Series(True, index=groups.index)
        ),
        params=(("sweep", "widening"),),
    )
    spec.rows(_groups())
    spec.generate(_context())
    assert seen == {"generate": "widening", "rows": "widening"}


def test_a_comparison_without_params_still_takes_one_argument() -> None:
    """The three that are registered one by one did not change signature."""
    calls: list[object] = []
    spec = cmp.Comparison(slug="probe", help="", target=calls.append)
    ctx = _context()
    spec.generate(ctx)
    assert calls == [ctx]
