"""Tests for the declared options of ``fugue run`` (``core/options.py``).

An option used to be written out four times — the parser, the argv of a
matrix cell's child, the campaign's ``Cell`` and the resume comparison — and a
strategy's switches had their own flags in the shared parser. Now each option
is declared once and everything else is derived from it; a strategy's switches
are ``Flag`` declarations asked for with ``--features``, in the format the
``features`` column records.

What matters most is that the recorded signature did not move: 1152 recorded
runs are keyed by it, and the thesis's figures select by the exact string.
"""

from __future__ import annotations

import argparse

import pytest

from fugue.core import campaign
from fugue.core.options import (
    OPTIONS,
    Flag,
    RunOptions,
    format_features,
    parse_features,
    validate_inputs,
)
from fugue.core.parser import build_parser
from fugue.strategies import STRATEGIES, feature_strategies, get_strategy


def _ns(**kwargs) -> argparse.Namespace:
    """A parsed command line with every option at its default."""
    values = {dest: spec.parser_default() for dest, spec in OPTIONS.items()}
    return argparse.Namespace(**{**values, **kwargs})


# ── The signature is the one the campaign recorded ───────────────────────────

# The six ablation configurations as the campaign ran and recorded them.
LADDER = [
    (False, "vf:0,s:0,fl:0"),
    (False, "vf:1,s:0,fl:0"),
    (False, "vf:1,s:1,fl:0"),
    (False, "vf:1,s:1,fl:1"),
    (True, "vf:1,s:0,fl:0"),
    (True, "vf:1,s:0,fl:1"),
]


@pytest.mark.parametrize(("compiled", "signature"), LADDER)
def test_asking_for_a_signature_records_that_signature(
    compiled: bool, signature: str
) -> None:
    opts = RunOptions(
        executor="unified_model", compile=compiled, features=parse_features(signature)
    )
    assert opts.features_csv == signature


def test_the_keys_and_their_order_are_the_columns() -> None:
    assert [f.key for f in get_strategy("unified_model").features] == ["vf", "s", "fl"]


def test_only_the_unified_model_declares_switches() -> None:
    assert [s.slug for s in feature_strategies()] == ["unified_model"]
    assert RunOptions(executor="seq").features_csv == ""


# ── Parsing --features ───────────────────────────────────────────────────────


def test_a_token_parses_into_switches_and_back() -> None:
    assert parse_features("vf:1, s:0,fl:1") == {"vf": True, "s": False, "fl": True}
    assert format_features({"vf": True, "s": False}) == "vf:1,s:0"
    assert parse_features("") == {}


@pytest.mark.parametrize(
    ("token", "message"),
    [("vf", "not KEY:0 or KEY:1"), ("vf:2", "must be 0 or 1"), ("s:1,s:0", "twice")],
)
def test_a_malformed_token_says_what_is_wrong(token: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_features(token)


def test_several_values_are_several_cells(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp01"])
    cells = campaign.expand(
        _ns(exp=["exp01"], executor=["unified_model"], features=["vf:0", "vf:1"])
    )
    assert [c.features_csv for c in cells] == ["vf:0,s:1,fl:1", "vf:1,s:1,fl:1"]


# ── Reading switches ─────────────────────────────────────────────────────────


def test_enabled_reads_the_effective_value() -> None:
    opts = RunOptions(executor="unified_model", compile=True)
    # Asked for nothing: streams default on, and compiling turns them off.
    assert not opts.enabled("s")
    assert opts.enabled("vf", "fl")
    assert opts.any_enabled("s", "fl")
    assert not opts.any_enabled("s")


def test_an_unknown_key_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown feature 'zz'"):
        RunOptions(executor="unified_model").enabled("zz")
    with pytest.raises(ValueError, match="declared: none"):
        RunOptions(executor="seq").enabled("vf")


def test_a_plugin_declares_its_own_switch(monkeypatch) -> None:
    """No edit to the parser, the campaign or the resume check."""
    from fugue.strategies import Strategy, register_strategy

    monkeypatch.setattr(STRATEGIES, "_entries", dict(STRATEGIES._entries))

    @register_strategy
    class Toy(Strategy):
        slug = "toy"
        label = "Toy"
        implementation = "fugue.strategies.sequential:SequentialStrategy"
        trainer = "fugue.strategies.sequential:SequentialTrainer"
        features = (Flag("a", "alpha", default=False),)

    opts = RunOptions(executor="toy")
    assert opts.features_csv == "a:0"
    assert RunOptions(executor="toy", features={"a": True}).enabled("a")
    assert validate_inputs(_ns(executor=["toy"], features=["a:1"])) == []


# ── One cell ─────────────────────────────────────────────────────────────────


def test_every_option_is_an_attribute_of_a_cell() -> None:
    opts = RunOptions()
    for dest, spec in OPTIONS.items():
        if spec.scope != "campaign":
            assert hasattr(opts, dest), dest


def test_a_cell_is_immutable_and_replace_copies() -> None:
    opts = RunOptions(seed=1)
    with pytest.raises(AttributeError):
        opts.seed = 2  # type: ignore[misc]
    assert opts.replace(seed=2).seed == 2
    assert opts.seed == 1
    with pytest.raises(TypeError, match="unknown option"):
        RunOptions(bogus=1)


def test_a_cell_survives_pickling() -> None:
    import pickle

    opts = RunOptions(exp="exp01", executor="unified_model", features={"s": False})
    assert pickle.loads(pickle.dumps(opts)) == opts


def test_the_child_argv_round_trips_through_the_parser(monkeypatch) -> None:
    monkeypatch.setattr(campaign, "parse_selection", lambda t, k: ["exp01"])
    parent = build_parser().parse_args(
        [
            "--exp",
            "exp01",
            "--exec",
            "unified_model",
            "--compile",
            "--features",
            "fl:0",
            "--seed",
            "7",
            "--num-workers",
            "2",
            "--vram-safety",
            "0.8",
            "--keep-last-batch",
        ]
    )
    (cell,) = campaign.expand(parent)
    (again,) = campaign.expand(build_parser().parse_args(cell.argv()))
    assert again == cell


def test_resume_identity_is_declared_with_the_options() -> None:
    columns = {spec.resume for spec in RunOptions().identity()}
    assert columns == {
        "exp_id",
        "executor",
        "compile",
        "scheduler",
        "features",
        "seed",
        "split_seed",
        "num_workers",
        "compile_mode",
        "drop_last",
    }


# ── validate_inputs ──────────────────────────────────────────────────────────


def test_a_good_command_line_has_no_problems() -> None:
    assert validate_inputs(_ns(exp=["exp01"], executor=["seq", "unified_model"])) == []


def test_an_unknown_strategy_is_reported() -> None:
    (problem,) = validate_inputs(_ns(executor=["seq", "warp"]))
    assert "unknown strategy 'warp'" in problem


def test_a_switch_must_belong_to_a_selected_strategy() -> None:
    (problem,) = validate_inputs(_ns(executor=["mp", "ray"], features=["vf:0"]))
    assert "'vf' is not a switch of mp, ray" in problem
    assert "declared: none" in problem


def test_a_switch_value_must_be_zero_or_one() -> None:
    (problem,) = validate_inputs(_ns(executor=["unified_model"], features=["vf:2"]))
    assert "must be 0 or 1" in problem


def test_every_problem_of_a_features_token_is_reported() -> None:
    """A bad value does not hide the unknown keys beside it."""
    problems = validate_inputs(
        _ns(executor=["seq", "ray"], features=["vf:0,fl:2,vf:1"])
    )
    assert sorted(problems) == sorted(
        [
            "--features: 'vf' is not a switch of seq, ray (declared: none)",
            "--features: 'fl' is not a switch of seq, ray (declared: none)",
            "--features: fl:2 must be 0 or 1",
            "--features: 'vf' is given twice in 'vf:0,fl:2,vf:1'",
        ]
    )


def test_a_scheduler_needs_a_strategy_that_takes_one() -> None:
    (problem,) = validate_inputs(_ns(executor=["seq"], scheduler=["asha"]))
    assert "none of seq takes a scheduler" in problem
    (problem,) = validate_inputs(_ns(executor=["ray"], scheduler=["lottery"]))
    assert "unknown scheduler 'lottery'" in problem


def test_an_unknown_experiment_is_reported() -> None:
    (problem,) = validate_inputs(_ns(exp=["exp99"]))
    assert "unknown experiment 'exp99'" in problem


def test_an_adhoc_run_names_its_own_experiment() -> None:
    """A matrix child of an ad-hoc run gets --exp with the id it defines after
    parsing: not in the registry yet, and not an error."""
    assert validate_inputs(_ns(exp=["mine"], model=["mlp"], dataset=["mnist"])) == []


@pytest.mark.parametrize(
    ("dest", "value", "message"),
    [
        ("k", 0, "--k: must be at least 1"),
        ("epochs", -1, "--epochs: must be at least 1"),
        ("batch_size", 0, "--batch-size: must be at least 1"),
        ("passes", 0, "--passes: must be at least 1"),
        ("max_parallel", 0, "--max-parallel: must be at least 1"),
        ("num_workers", -1, "--num-workers: must be 0 or more"),
        ("vram_safety", 1.5, "--vram-safety: must be in (0, 1]"),
        ("ram_safety", 0.0, "--ram-safety: must be in (0, 1]"),
    ],
)
def test_each_range_is_checked(dest: str, value: object, message: str) -> None:
    (problem,) = validate_inputs(_ns(**{dest: value}))
    assert problem.startswith(message)


def test_every_problem_is_reported_at_once(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(
            [
                "--exp",
                "exp99",
                "--exec",
                "warp",
                "--features",
                "zz:1",
                "--k",
                "0",
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    for fragment in ("--k:", "unknown strategy 'warp'", "'zz'", "exp99"):
        assert fragment in err


def test_validate_takes_the_run_flags(capsys) -> None:
    """`fugue validate` checks a command line with the same function."""
    from fugue.core.commands import main

    with pytest.raises(SystemExit) as exc:
        main(["validate", "--exec", "warp"])
    assert exc.value.code == 2
    assert "unknown strategy 'warp'" in capsys.readouterr().err
