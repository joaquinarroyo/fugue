"""Tests for core.cli argparse contract.

Verifies that the CLI accepts/rejects flag combinations as expected without
actually launching an experiment.
"""

from __future__ import annotations

import pytest

from core.cli import build_parser


def test_minimal_invocation_parses() -> None:
    args = build_parser().parse_args(["--exp", "E01"])
    assert args.exp == ["E01"]
    assert args.executor == ["seq"]  # default
    assert args.compile == "off"  # default
    assert args.scheduler == ["fifo"]  # default
    assert args.seed == 42
    assert args.gpu == 0
    assert args.passes == 1


def test_selectors_take_several_values() -> None:
    args = build_parser().parse_args(
        [
            "--exp",
            "E01",
            "E03:E05",
            "--exec",
            "seq",
            "mp",
            "--scheduler",
            "fifo",
            "asha",
        ]
    )
    assert args.exp == ["E01", "E03:E05"]
    assert args.executor == ["seq", "mp"]
    assert args.scheduler == ["fifo", "asha"]


def test_executor_choices_accepted() -> None:
    for exec_name in ("seq", "mp", "ray", "unified_model"):
        args = build_parser().parse_args(["--exp", "E01", "--exec", exec_name])
        assert args.executor == [exec_name]


def test_invalid_executor_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E01", "--exec", "bogus"])


def test_scheduler_choices_accepted() -> None:
    for sched in ("fifo", "asha", "median", "hyperband"):
        args = build_parser().parse_args(
            ["--exp", "E12", "--exec", "ray", "--scheduler", sched]
        )
        assert args.scheduler == [sched]


def test_invalid_scheduler_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E12", "--scheduler", "lottery"])


def test_compile_is_off_on_or_both() -> None:
    parse = build_parser().parse_args
    assert parse(["--exp", "E01"]).compile == "off"
    assert parse(["--exp", "E01", "--compile"]).compile == "on"
    assert parse(["--exp", "E01", "--compile", "both"]).compile == "both"
    with pytest.raises(SystemExit):
        parse(["--exp", "E01", "--compile", "maybe"])


def test_unified_model_baseline_flag() -> None:
    args = build_parser().parse_args(["--exp", "E12", "--unified-model-baseline"])
    assert args.unified_model_baseline is True


def test_enable_flags_default_to_none_so_master_switch_can_resolve() -> None:
    args = build_parser().parse_args(["--exp", "E12"])
    # All enable-* flags default to None (sentinel for "user did not pass it")
    assert args.enable_streams is None
    assert args.enable_fused_loss is None
    assert args.enable_vectorized_fwd is None


def test_enable_flag_explicit_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--exp",
            "E12",
            "--unified-model-baseline",
            "--enable-streams",
            "--no-enable-fused-loss",
        ]
    )
    assert args.enable_streams is True
    assert args.enable_fused_loss is False


def test_no_save_results_is_a_flag() -> None:
    args = build_parser().parse_args(["--exp", "E01", "--no-save-results"])
    assert args.no_save_results is True


def test_seed_and_split_seed_independent() -> None:
    args = build_parser().parse_args(
        ["--exp", "E01", "--seed", "7", "--split-seed", "99"]
    )
    assert args.seed == 7
    assert args.split_seed == 99


def test_exp_is_required() -> None:
    # Listing and validating are their own sub-commands (`fugue list`,
    # `fugue validate`), so `fugue run` has nothing to do without --exp.
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
