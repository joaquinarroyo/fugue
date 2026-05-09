"""Tests for experiments.cli argparse contract.

Verifies that the CLI accepts/rejects flag combinations as expected without
actually launching an experiment.
"""

from __future__ import annotations

import pytest

from experiments.cli import build_parser


def test_minimal_invocation_parses() -> None:
    args = build_parser().parse_args(["--exp", "E01"])
    assert args.exp == "E01"
    assert args.executor == "seq"          # default
    assert args.compile is False           # default
    assert args.scheduler == "fifo"        # default
    assert args.seed == 42
    assert args.gpu == 0


def test_executor_choices_accepted() -> None:
    for exec_name in ("seq", "mp", "ray", "unifiednn"):
        args = build_parser().parse_args(["--exp", "E01", "--exec", exec_name])
        assert args.executor == exec_name


def test_invalid_executor_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E01", "--exec", "bogus"])


def test_scheduler_choices_accepted() -> None:
    for sched in ("fifo", "asha", "median", "hyperband"):
        args = build_parser().parse_args(
            ["--exp", "E12", "--exec", "ray", "--scheduler", sched]
        )
        assert args.scheduler == sched


def test_invalid_scheduler_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--exp", "E12", "--scheduler", "lottery"])


def test_compile_is_boolean_flag() -> None:
    args = build_parser().parse_args(["--exp", "E01", "--compile"])
    assert args.compile is True


def test_unifiednn_baseline_flag() -> None:
    args = build_parser().parse_args(["--exp", "E12", "--unifiednn-baseline"])
    assert args.unifiednn_baseline is True


def test_enable_flags_default_to_none_so_master_switch_can_resolve() -> None:
    args = build_parser().parse_args(["--exp", "E12"])
    # All enable-* flags default to None (sentinel for "user did not pass it")
    assert args.enable_streams is None
    assert args.enable_fused_loss is None
    assert args.enable_fused_optimizer is None
    assert args.enable_batch_rr is None


def test_enable_flag_explicit_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--exp", "E12",
            "--unifiednn-baseline",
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


def test_list_flag_does_not_require_exp() -> None:
    # `--list` is allowed without --exp; main() short-circuits to list_experiments()
    args = build_parser().parse_args(["--list"])
    assert args.list is True
    assert args.exp is None
