"""The group's steady-state memory from its jobs', by how the executor runs them."""

from __future__ import annotations

import torch

from fugue.strategies.base import _group_steady_vram
from fugue.strategies.catalog import get_strategy
from fugue.training.callbacks import mark_warmup_done, steady_vram_mb

ROWS = [{"vram_steady_mb": v} for v in (300.0, 250.0, 280.0)]


def test_jobs_in_concurrent_processes_add_up() -> None:
    assert _group_steady_vram(get_strategy("mp"), ROWS, 3) == 830.0
    assert _group_steady_vram(get_strategy("ray"), ROWS, None) == 830.0


def test_a_layout_in_waves_adds_only_what_runs_together() -> None:
    assert _group_steady_vram(get_strategy("mp"), ROWS, 2) == 580.0


def test_one_process_for_every_job_takes_the_largest() -> None:
    assert _group_steady_vram(get_strategy("seq"), ROWS, None) == 300.0
    assert _group_steady_vram(get_strategy("unified_model"), ROWS, 3) == 300.0


def test_no_measurement_leaves_it_blank() -> None:
    assert _group_steady_vram(get_strategy("mp"), [{"vram_steady_mb": None}], 1) is None


def test_a_missing_job_blanks_the_group_rather_than_shrinking_it() -> None:
    assert (
        _group_steady_vram(get_strategy("mp"), [*ROWS, {"vram_steady_mb": None}], 4)
        is None
    )


def test_off_the_gpu_there_is_nothing_to_measure() -> None:
    cpu = torch.device("cpu")
    mark_warmup_done(cpu)
    assert steady_vram_mb(cpu) is None


def test_a_trial_stopped_at_its_first_epoch_is_left_out():
    stopped = {"vram_steady_mb": None, "early_stopped": True, "epochs_run": 1}
    assert _group_steady_vram(get_strategy("ray"), [*ROWS, stopped], None) == 830.0


def test_a_trial_stopped_later_without_a_figure_still_blanks_the_group():
    odd = {"vram_steady_mb": None, "early_stopped": True, "epochs_run": 3}
    assert _group_steady_vram(get_strategy("ray"), [*ROWS, odd], None) is None


def test_a_process_no_job_owns_adds_its_memory_once():
    rows = [{**r, "pid": 10 + i} for i, r in enumerate(ROWS)]
    seen = {10: 300.0, 11: 250.0, 12: 280.0, 99: 150.0}
    assert _group_steady_vram(get_strategy("mp"), rows, 3, seen) == 980.0


def test_without_other_processes_nothing_is_added():
    rows = [{**r, "pid": 10 + i} for i, r in enumerate(ROWS)]
    assert _group_steady_vram(get_strategy("mp"), rows, 3, {10: 300.0}) == 830.0
