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

from fugue.strategies import mps as mps_mod
from fugue.strategies.mps import MPSManager, exclusive_process


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


class _Invocation(list):
    """The argv of one subprocess call, carrying the env it was given.

    A list subclass so the existing assertions on ``calls`` keep reading as
    lists of argv, while the environment — which is the whole subject of
    :func:`test_start_scopes_cuda_visible_devices_to_the_daemon` — is reachable
    on the same object.
    """

    def __init__(self, cmd: list[str], env: dict[str, str] | None) -> None:
        super().__init__(cmd)
        self.env = env


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[_Invocation]:
    """Record every subprocess invocation instead of running it."""
    recorded: list[_Invocation] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> _Result:
        recorded.append(_Invocation(cmd, kwargs.get("env")))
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
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
) -> None:
    """Restarting a working daemon would tear down every client attached to it."""
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(tmp_path))
    (tmp_path / "control").touch()
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: True))
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "elsewhere")
    monkeypatch.setenv("CUDA_MPS_LOG_DIRECTORY", "elsewhere")
    assert MPSManager.start(gpu_index=0) is True
    assert {c[0] for c in calls} <= {"pgrep"}  # looked at, not touched
    # Its clients still have to find it.
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path)


# ── Whose daemon it is ───────────────────────────────────────────────────────


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize(
    ("owner", "signed", "refused"),
    [
        (None, "", True),
        ("alive", "70", True),
        ("dead", "70", False),
        # Ours is gone, and the one running is somebody else's.
        ("dead", "71", True),
        ("dead", "", True),
    ],
)
def test_only_a_dead_runs_daemon_is_taken_over(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    owner: str | None,
    signed: str,
    refused: bool,
) -> None:
    """A run used to adopt any daemon and stop it at the end, whoever was
    using it."""
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(tmp_path))
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: True))
    monkeypatch.setattr(MPSManager, "_daemon_pids", staticmethod(lambda: {70}))
    if owner is not None:
        pid = os.getpid() if owner == "alive" else _dead_pid()
        (tmp_path / MPSManager.OWNER_FILE).write_text(f"{pid} {signed}")
    if refused:
        with pytest.raises(RuntimeError, match="did not start"):
            MPSManager.refuse_a_shared_daemon()
    else:
        MPSManager.refuse_a_shared_daemon()


def test_stopping_the_daemon_drops_the_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
) -> None:
    """Left behind, it named a dead run, and the next daemon to appear, whoever
    started it, passed for that run's."""
    monkeypatch.setattr(MPSManager, "PIPE_DIR", str(tmp_path))
    monkeypatch.setattr(mps_mod.time, "sleep", lambda s: None)
    states = iter([True, False])
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: next(states)))
    MPSManager._sign()
    assert (tmp_path / MPSManager.OWNER_FILE).exists()
    assert MPSManager.stop() is True
    assert not (tmp_path / MPSManager.OWNER_FILE).exists()


def test_a_failed_layout_still_stops_the_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan comes after the server is up; when it fails, stop() still
    takes the server down."""
    from fugue.strategies.base import RunContext

    stopped: list[bool] = []
    monkeypatch.setattr(mps_mod, "gpu_compute_mode", lambda i: "EXCLUSIVE_PROCESS")
    monkeypatch.setattr(MPSManager, "is_running", staticmethod(lambda: False))
    monkeypatch.setattr(MPSManager, "start", staticmethod(lambda **kw: True))
    monkeypatch.setattr(MPSManager, "stop", staticmethod(lambda: stopped.append(True)))

    def boom(*a: Any, **k: Any) -> None:
        raise KeyError("ram_mb")

    executor = mps_mod.MPSDispatcher()
    monkeypatch.setattr(executor, "budget", lambda i: None)
    monkeypatch.setattr(executor, "plan", boom)
    run = RunContext(executor, [object()], gpu_index=0, seed=0)  # type: ignore[list-item]
    with pytest.raises(KeyError):
        executor.start(run)
    executor.stop(run)
    assert stopped == [True]
    executor.stop(run)
    assert stopped == [True], "a second stop() changes nothing"


def test_start_restarts_a_healthy_daemon_when_forced(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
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


def _start_on(monkeypatch, tmp_path, gpu_index: int) -> tuple[str, str]:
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
    MPSManager.start(gpu_index=gpu_index, timeout=0.01)
    return pipe, log


def test_start_exports_the_environment_the_workers_inherit(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
) -> None:
    """Worker processes find the daemon through these two variables. If they
    are not set, every worker opens its own CUDA context and the run measures
    plain multiprocessing while claiming to measure MPS."""
    pipe, log = _start_on(monkeypatch, tmp_path, gpu_index=3)

    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == pipe
    assert os.environ["CUDA_MPS_LOG_DIRECTORY"] == log


def test_start_scopes_cuda_visible_devices_to_the_daemon(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
) -> None:
    """The daemon gets it; this process does not, and neither do the workers.

    Exporting it here was invisible for ``--gpu 0``, where the remap is the
    identity, and broke every other value: the workers inherited a view holding
    one device at index 0 and then asked for ``cuda:gpu_index``, which is an
    invalid ordinal — every worker dying before it trains, and (before the
    result tags were read) a group row written as if they had not.
    """
    _start_on(monkeypatch, tmp_path, gpu_index=3)

    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    daemon = next(c for c in calls if c[0] == "nvidia-cuda-mps-control")
    assert daemon.env is not None
    assert daemon.env["CUDA_VISIBLE_DEVICES"] == "3"
    # And it still finds its own pipe directory.
    assert daemon.env["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path / "pipe")


def test_start_creates_the_pipe_and_log_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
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
    monkeypatch: pytest.MonkeyPatch, tmp_path, calls: list[_Invocation]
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
    monkeypatch: pytest.MonkeyPatch, calls: list[_Invocation]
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


def test_set_compute_mode_falls_back_to_non_interactive_sudo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain nvidia-smi fails without root; sudo -n must never prompt."""
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        rc = 0 if cmd[0] == "sudo" else 1
        return subprocess.CompletedProcess(cmd, rc, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert MPSManager.set_compute_mode(0, "EXCLUSIVE_PROCESS") == (True, "")
    assert calls[0][0] == "nvidia-smi"
    assert calls[1][:2] == ["sudo", "-n"]


def test_set_compute_mode_reports_what_nvidia_smi_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blaming root for "In use by another client" sends people to fix the
    wrong thing."""
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 1, "", "Unable to set compute mode: In use by another client"
        ),
    )
    ok, why = MPSManager.set_compute_mode(0, "EXCLUSIVE_PROCESS")
    assert ok is False
    assert "another client" in why


def _modes(monkeypatch: pytest.MonkeyPatch, current: str | None) -> list[str]:
    """Arrange the GPU in ``current`` and record every mode we try to set."""
    asked: list[str] = []

    def record(gpu_index: int, mode: str) -> tuple[bool, str]:
        asked.append(mode)
        return True, ""

    monkeypatch.setattr(mps_mod, "gpu_compute_mode", lambda idx: current)
    monkeypatch.setattr(MPSManager, "set_compute_mode", staticmethod(record))
    return asked


def test_the_mode_is_restored_when_the_body_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole reason this is a context manager: MPSManager.start() failing
    used to escape before the restore, stranding the GPU — and the next run
    then read EXCLUSIVE_PROCESS as the mode to put back, so nothing ever did."""
    asked = _modes(monkeypatch, "DEFAULT")
    with (
        pytest.raises(RuntimeError, match="MPS start failed"),
        exclusive_process(0),
    ):
        raise RuntimeError("MPS start failed")
    assert asked == ["EXCLUSIVE_PROCESS", "DEFAULT"]


def test_a_gpu_already_exclusive_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _modes(monkeypatch, "EXCLUSIVE_PROCESS")
    with exclusive_process(0):
        pass
    assert asked == []


def test_a_prohibited_gpu_is_a_refusal_not_a_mode_to_negotiate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Root can flip it, which is exactly why it must not: someone locked the
    device out of compute use on purpose."""
    asked = _modes(monkeypatch, "PROHIBITED")
    with pytest.raises(RuntimeError, match="PROHIBITED"), exclusive_process(0):
        pass
    assert asked == []


@pytest.mark.parametrize("mode", ["UNKNOWN", "EXCLUSIVE_THREAD"])
def test_a_mode_that_cannot_be_set_back_is_not_switched_away_from(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """nvidia-smi rejects both, so switching would strand the GPU with the
    restore issuing an invalid command."""
    asked = _modes(monkeypatch, mode)
    with exclusive_process(0):
        pass
    assert asked == []


def test_an_unreadable_mode_warns_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _modes(monkeypatch, None)
    with exclusive_process(0):
        pass
    assert asked == []
