"""Tests for MPSManager — the CUDA MPS daemon lifecycle, with subprocess mocked.

The daemon only exists on a GPU host, but every decision around it is ordinary
control flow reached through ``subprocess.run``: whether it is already running,
whether to restart a healthy one, and what environment the workers inherit.
Getting the last one wrong is how an MPS campaign silently runs without MPS.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any

import pytest

from core.executors import mps as mps_mod
from core.executors.mps import MPSManager
from helpers import hardware


class _FakeNvml:
    """Just enough NVML to answer a compute-mode query."""

    def __init__(self, mode: int) -> None:
        self._mode = mode

    def nvmlDeviceGetHandleByIndex(self, index: int) -> object:  # noqa: N802
        return object()

    def nvmlDeviceGetComputeMode(self, handle: object) -> int:  # noqa: N802
        return self._mode

    def nvmlSystemGetDriverVersion(self) -> str:  # noqa: N802
        return "610.57.04"

    def nvmlDeviceGetMemoryInfo(self, handle: object) -> object:  # noqa: N802
        raise RuntimeError("not needed by these tests")


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record every subprocess invocation instead of running it."""
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> _Result:
        recorded.append(list(cmd))
        return _Result(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return recorded


# ── is_running ───────────────────────────────────────────────────────────────


def test_is_running_true_when_pgrep_finds_the_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Result(0))
    assert MPSManager.is_running() is True


def test_is_running_false_when_pgrep_finds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Result(1))
    assert MPSManager.is_running() is False


def test_is_running_false_when_pgrep_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a host without pgrep the answer is 'no', not a crash mid-campaign."""

    def boom(*a: Any, **k: Any) -> None:
        raise FileNotFoundError("pgrep")

    monkeypatch.setattr(subprocess, "run", boom)
    assert MPSManager.is_running() is False


# ── start ────────────────────────────────────────────────────────────────────


def test_start_is_a_noop_when_the_daemon_is_already_healthy(
    monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    """Restarting a working daemon would tear down every client attached to it."""
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    assert MPSManager.start(gpu_index=0) is True
    assert calls == []


def test_start_restarts_a_healthy_daemon_when_forced(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[list[str]]
) -> None:
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(tmp_path / "pipe"))
    monkeypatch.setattr(MPSManager, "LOG_DIR", str(tmp_path / "log"))
    states = iter([True, True, False, False, False])
    monkeypatch.setattr(
        MPSManager, "is_running", staticmethod(lambda: next(states, False))
    )
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    MPSManager.start(gpu_index=0, timeout=0.01, force_restart=True)
    assert calls, "a forced restart must reach the daemon"


def test_start_exports_the_environment_the_workers_inherit(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[list[str]]
) -> None:
    """Worker processes find the daemon through these three variables. If they
    are not set, every worker opens its own CUDA context and the run measures
    plain multiprocessing while claiming to measure MPS."""
    pipe = str(tmp_path / "pipe")
    log = str(tmp_path / "log")
    monkeypatch.setattr(MPSManager, "PIPE_DIR", pipe)
    monkeypatch.setattr(MPSManager, "LOG_DIR", log)
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "CUDA_MPS_PIPE_DIRECTORY",
        "CUDA_MPS_LOG_DIRECTORY",
    ):
        monkeypatch.delenv(var, raising=False)

    MPSManager.start(gpu_index=3, timeout=0.01)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == pipe
    assert os.environ["CUDA_MPS_LOG_DIRECTORY"] == log


def test_start_creates_the_pipe_and_log_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[list[str]]
) -> None:
    pipe = tmp_path / "pipe"
    log = tmp_path / "log"
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(pipe))
    monkeypatch.setattr(MPSManager, "LOG_DIR", str(log))
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    MPSManager.start(gpu_index=0, timeout=0.01)
    assert pipe.is_dir()
    assert log.is_dir()


def test_start_launches_the_control_daemon(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[list[str]]
) -> None:
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(tmp_path / "pipe"))
    monkeypatch.setattr(MPSManager, "LOG_DIR", str(tmp_path / "log"))
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    MPSManager.start(gpu_index=0, timeout=0.01)
    launched = [c for c in calls if "nvidia-cuda-mps-control" in " ".join(c)]
    assert launched, f"expected the daemon launch, got {calls}"


# ── stop ─────────────────────────────────────────────────────────────────────


def test_stop_terminates_the_server(
    monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]
) -> None:
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    MPSManager.stop()
    joined = " ".join(" ".join(c) for c in calls)
    assert "nvidia-cuda-mps" in joined


def test_stop_survives_a_missing_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopping something that is not there must not fail a teardown path."""

    def boom(*a: Any, **k: Any) -> None:
        raise FileNotFoundError("pkill")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    assert MPSManager.stop() in (True, False)


# ── PATH handling ────────────────────────────────────────────────────────────


def test_ensure_path_adds_usr_sbin(monkeypatch: pytest.MonkeyPatch) -> None:
    """nvidia-cuda-mps-server lives in /usr/sbin, which is not on every PATH."""
    monkeypatch.setenv("PATH", "/usr/bin")
    MPSManager._ensure_path()
    assert "/usr/sbin" in os.environ["PATH"]


def test_ensure_path_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/usr/sbin")
    MPSManager._ensure_path()
    assert os.environ["PATH"].count("/usr/sbin") == 1


# ── Compute mode ─────────────────────────────────────────────────────────────


def test_compute_mode_is_none_when_nvml_cannot_answer(monkeypatch) -> None:
    """No GPU, no NVML, no crash: the caller must be able to warn instead."""
    monkeypatch.setattr(hardware, "_NVML_OK", False)
    assert hardware.gpu_compute_mode(0) is None


def test_compute_mode_maps_the_nvml_constant(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    monkeypatch.setattr(
        hardware, "pynvml", _FakeNvml(mode=3), raising=False
    )  # EXCLUSIVE_PROCESS
    assert hardware.gpu_compute_mode(0) == "EXCLUSIVE_PROCESS"


def test_env_info_records_the_compute_mode(monkeypatch) -> None:
    """The point of the whole thing: a run can never be silently mislabelled."""
    monkeypatch.setattr(hardware, "_NVML_OK", True)
    monkeypatch.setattr(hardware, "pynvml", _FakeNvml(mode=0), raising=False)
    assert hardware.HardwareInfo.get_env_info()["gpu_compute_mode"] == "DEFAULT"


def test_set_compute_mode_falls_back_to_non_interactive_sudo(monkeypatch) -> None:
    """A plain nvidia-smi fails without root; sudo -n must never prompt."""
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        rc = 0 if cmd[0] == "sudo" else 1
        return subprocess.CompletedProcess(cmd, rc, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert MPSManager.set_compute_mode(0, "EXCLUSIVE_PROCESS") is True
    assert calls[0][0] == "nvidia-smi"
    assert calls[1][:2] == ["sudo", "-n"]


def test_set_compute_mode_gives_up_instead_of_raising(monkeypatch) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "no permission"),
    )
    assert MPSManager.set_compute_mode(0, "EXCLUSIVE_PROCESS") is False
