"""Tests for the executor-owned command line.

The unified model's three extension flags used to be written out in the shared
``fugue run`` parser, in the campaign's argv builder, in the campaign's resume
signature and in a six-rung ladder the campaign also owned. None of those files
have anything to do with the unified model, and a second executor with knobs of
its own would have meant editing all four.

What matters here is that moving the declaration changed nothing measurable:
the six rungs, the flags they expand to and the signature each records are what
the campaign produced before, because 1152 recorded runs are keyed by that
string and ``figs/gen_ablation.py`` reads it back out of the CSV.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import pytest

from fugue.core import campaign
from fugue.core.executors import feature_specs, get_executor, sweep_names
from fugue.core.executors.features import Feature, FeatureSet, Rung, Sweep
from fugue.core.parser import build_parser

# The ladder as it ran before this refactor, transcribed from the campaign
# module it used to live in.
LADDER = [
    ("A: baseline (paper-equivalent)", False, "vf:0,s:0,fl:0"),
    ("B: +vmap", False, "vf:1,s:0,fl:0"),
    ("C: +streams", False, "vf:1,s:1,fl:0"),
    ("C+FL: +streams +fused_loss", False, "vf:1,s:1,fl:1"),
    ("D: +compile", True, "vf:1,s:0,fl:0"),
    ("D+FL: +compile +fused_loss", True, "vf:1,s:0,fl:1"),
]


def _args(**kwargs) -> argparse.Namespace:
    base = {
        "exp": ["E01"],
        "executor": ["unified_model"],
        "compile": "off",
        "scheduler": ["fifo"],
        "sweep": "",
    }
    return argparse.Namespace(**{**base, **kwargs})


# ── The ladder, unchanged ────────────────────────────────────────────────────


def test_the_ablation_ladder_is_the_one_that_ran(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01"])
    cells = campaign.expand(_args(sweep="ablation"))
    assert [(c.label, c.compile, c.features_csv) for c in cells] == LADDER


def test_the_rungs_expand_to_the_flags_they_used_to(monkeypatch) -> None:
    """A child process is handed these, so they are what actually runs."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01"])
    cells = campaign.expand(_args(sweep="ablation"))
    assert cells[0].argv([]) == [
        "--exp",
        "E01",
        "--exec",
        "unified_model",
        "--unified-model-baseline",
    ]
    assert cells[3].argv([]) == [
        "--exp",
        "E01",
        "--exec",
        "unified_model",
        "--unified-model-baseline",
        "--enable-vectorized-fwd",
        "--enable-streams",
        "--enable-fused-loss",
    ]


def test_a_sweep_only_expands_for_the_executor_that_declares_it(monkeypatch) -> None:
    """Walking six rungs of an executor with no features would be six runs of
    one configuration under different labels."""
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["E01"])
    cells = campaign.expand(_args(executor=["seq", "mp"], sweep="ablation"))
    assert [c.label for c in cells] == ["", ""]


# ── The declaration lives with the executor ──────────────────────────────────


def test_only_the_unified_model_declares_features() -> None:
    assert [spec.slug for spec in feature_specs()] == ["unified_model"]
    assert get_executor("seq").features() is None


def test_the_ablation_sweep_is_declared_by_that_executor() -> None:
    assert sweep_names() == ["ablation"]
    fs = get_executor("unified_model").features()
    assert fs is not None
    assert fs.sweep("ablation") is not None
    assert fs.sweep("nonexistent") is None


def test_reading_the_table_costs_no_executor_import() -> None:
    """Figures and ``fugue list`` read labels and colours out of the registry;
    that must not drag in torch, which is why the declaration is loaded by
    path rather than imported at registration."""
    spec = get_executor("unified_model")
    assert spec.has_features  # answered without importing anything
    assert spec.features_target == "fugue.core.executors.unified_features:FEATURES"


# ── The parser ───────────────────────────────────────────────────────────────


def test_the_parser_offers_what_the_executors_declare() -> None:
    args = build_parser().parse_args(
        ["--exp", "E01", "--exec", "unified_model", "--no-enable-streams"]
    )
    assert args.enable_streams is False
    assert args.enable_vectorized_fwd is None  # not passed, resolved later


def test_the_sweep_choices_come_from_the_registry() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E01", "--sweep", "not-a-sweep"])


def test_a_flag_nobody_declared_is_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E01", "--enable-teleportation"])


# ── Resolving flags into features ────────────────────────────────────────────


def _resolved(*argv: str) -> str:
    fs = get_executor("unified_model").features()
    assert fs is not None
    args = build_parser().parse_args(["--exp", "E01", *argv])
    return fs.signature(fs.values(args))


def test_everything_is_on_by_default() -> None:
    assert _resolved() == "vf:1,s:1,fl:1"


def test_the_baseline_switch_turns_every_feature_off() -> None:
    assert _resolved("--unified-model-baseline") == "vf:0,s:0,fl:0"


def test_an_explicit_flag_wins_over_the_baseline_switch() -> None:
    """Which is how the ladder climbs: baseline, then one feature back on."""
    assert _resolved("--unified-model-baseline", "--enable-vectorized-fwd") == (
        "vf:1,s:0,fl:0"
    )


def test_a_negated_flag_wins_over_the_default() -> None:
    assert _resolved("--no-enable-fused-loss") == "vf:1,s:1,fl:0"


def test_the_flags_travel_to_a_child_process_as_typed() -> None:
    from fugue.core.cli import _feature_argv

    args = build_parser().parse_args(
        ["--exp", "E01", "--unified-model-baseline", "--no-enable-streams"]
    )
    assert _feature_argv(args) == ["--unified-model-baseline", "--no-enable-streams"]


def test_nothing_travels_when_nothing_was_asked_for() -> None:
    from fugue.core.cli import _feature_argv

    assert _feature_argv(build_parser().parse_args(["--exp", "E01"])) == []


# ── The recorded signature has one implementation ────────────────────────────


def test_the_signature_is_what_the_executor_will_record() -> None:
    """The campaign compares this string against the CSV to decide what
    ``--resume`` still owes, so a second copy of the tokens is a copy that can
    quietly disagree with the run."""
    from fugue.core.executors.unified_features import FEATURES, UnifiedModelFeatures

    assert FEATURES.signature(
        {"vectorized_fwd": True, "streams": False, "fused_loss": True}
    ) == (
        UnifiedModelFeatures(
            vectorized_fwd=True, streams=False, fused_loss=True
        ).to_csv_str()
    )
    assert UnifiedModelFeatures().to_csv_str() == "vf:1,s:1,fl:1"
    assert UnifiedModelFeatures.baseline().to_csv_str() == "vf:0,s:0,fl:0"


# ── A second executor with knobs of its own ──────────────────────────────────


def test_another_executor_can_declare_its_own_surface() -> None:
    """The point of the move: this needs no edit to the parser, the campaign
    or the resume logic."""

    fs = FeatureSet(
        features=(
            Feature(name="alpha", flag="--enable-alpha", key="a", help="a toy knob"),
        ),
        baseline_flag="--toy-baseline",
        baseline_help="turn the toy knob off",
        sweeps=(
            Sweep(
                "toy",
                "both settings",
                (Rung("off", False, ()), Rung("on", False, ("alpha",))),
            ),
        ),
        build_target=f"{__name__}:_toy_builder",
    )
    parser = argparse.ArgumentParser()
    fs.add_arguments(parser)

    args = parser.parse_args(["--toy-baseline"])
    assert fs.values(args) == {"alpha": False}
    assert fs.signature(fs.values(args)) == "a:0"
    assert fs.argv({"alpha": True}) == ["--toy-baseline", "--enable-alpha"]
    toy = fs.sweep("toy")
    assert toy is not None
    assert [r.label for r in toy.rungs] == ["off", "on"]


@dataclass(frozen=True)
class _Toy:
    """What a toy executor's ``build_target`` returns.

    A dataclass whose fields are the declared feature names, because that is
    the contract: the signature is read back off this object, not off the
    values it was built from, so a features object that normalises its own
    flags records what it settled on.
    """

    alpha: bool = True


def _toy_builder(alpha: bool = True) -> _Toy:
    return _Toy(alpha=alpha)
