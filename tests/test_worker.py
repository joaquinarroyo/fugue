"""The one start-up every process that trains goes through (training.worker)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import pytest
import torch

from fugue.helpers.utils import Utils
from fugue.training.trainer import UnitOptions
from fugue.training.worker import bootstrap


@pytest.fixture
def torch_state() -> Iterator[None]:
    """Put back what bootstrap changes process-wide."""
    benchmark = torch.backends.cudnn.benchmark
    deterministic = torch.backends.cudnn.deterministic
    algorithms = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    yield
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(algorithms, warn_only=True)
    torch.set_num_threads(threads)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU fallback")
def test_bootstrap_returns_the_cpu_without_a_gpu(torch_state: None) -> None:
    device, device_type = bootstrap(UnitOptions())
    assert device == torch.device("cpu")
    assert device_type == "cpu"


def test_bootstrap_benchmarks_unless_determinism_was_asked_for(
    torch_state: None,
) -> None:
    bootstrap(UnitOptions(deterministic=False))
    assert torch.backends.cudnn.benchmark is True

    # What a launching process with --deterministic hands its workers.
    bootstrap(UnitOptions(deterministic=True))
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_bootstrap_applies_the_inherited_thread_count(torch_state: None) -> None:
    bootstrap(UnitOptions(intraop_threads=2))
    assert torch.get_num_threads() == 2


def test_unit_options_carry_the_launching_process_settings(
    torch_state: None,
) -> None:
    """A worker rebuilds them from a dict and trains as the launcher chose."""
    Utils.set_determinism(True)
    torch.set_num_threads(3)
    opts = UnitOptions()
    assert (opts.deterministic, opts.intraop_threads) == (True, 3)
    assert UnitOptions(**dataclasses.asdict(opts)) == opts


def test_bootstrap_is_idempotent(torch_state: None) -> None:
    first = bootstrap(UnitOptions())
    assert bootstrap(UnitOptions()) == first
