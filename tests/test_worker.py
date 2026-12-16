"""The one start-up every process that trains goes through (training.worker)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from fugue.helpers.utils import Utils
from fugue.training.worker import INTRAOP_THREADS_ENV, bootstrap


@pytest.fixture
def torch_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Put back what bootstrap changes process-wide."""
    benchmark = torch.backends.cudnn.benchmark
    deterministic = torch.backends.cudnn.deterministic
    algorithms = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    # setenv first so the undo restores the variable's absence even after
    # Utils.set_determinism writes it straight into os.environ.
    for var in ("FUGUE_DETERMINISTIC", INTRAOP_THREADS_ENV):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    yield
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(algorithms, warn_only=True)
    torch.set_num_threads(threads)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU fallback")
def test_bootstrap_returns_the_cpu_without_a_gpu(torch_state: None) -> None:
    device, device_type = bootstrap(0)
    assert device == torch.device("cpu")
    assert device_type == "cpu"


def test_bootstrap_benchmarks_unless_determinism_was_asked_for(
    torch_state: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    Utils.set_determinism(False)
    bootstrap(0)
    assert torch.backends.cudnn.benchmark is True

    # What a launching process with --deterministic hands its workers.
    monkeypatch.setenv("FUGUE_DETERMINISTIC", "1")
    bootstrap(0)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_bootstrap_applies_the_inherited_thread_count(
    torch_state: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(INTRAOP_THREADS_ENV, "2")
    bootstrap(0)
    assert torch.get_num_threads() == 2


def test_bootstrap_is_idempotent(torch_state: None) -> None:
    first = bootstrap(0)
    assert bootstrap(0) == first
