"""What a run leaves behind when it ends, or is made to end."""

from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fugue.core import campaign


def _python(code: str, **env: str) -> subprocess.Popen[str]:
    clean = {k: v for k, v in os.environ.items() if k != "FUGUE_SCRATCH_DIR"}
    return subprocess.Popen(
        [sys.executable, "-c", code],
        env={**clean, **env},
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def test_the_users_inductor_cache_is_never_ours_to_wipe(tmp_path: Path) -> None:
    """A compiled run wipes the cache directory, and it used to take whichever
    one was exported."""
    mine = tmp_path / "torchinductor"
    out, _ = _python(
        "import os; from fugue.helpers.runtime_env import setup_process_env;"
        "setup_process_env(); print(os.environ['TORCHINDUCTOR_CACHE_DIR'])",
        TORCHINDUCTOR_CACHE_DIR=str(mine),
    ).communicate()
    assert out.strip() != str(mine)
    assert "fugue_" in out


def test_the_scratch_dir_is_shared_with_children_and_removed_by_its_owner(
    tmp_path: Path,
) -> None:
    code = (
        "import subprocess, sys;"
        "from fugue.helpers.runtime_env import scratch_dir;"
        "d = scratch_dir(); d.mkdir(parents=True);"
        "child = 'from fugue.helpers.runtime_env import scratch_dir;"
        "print(scratch_dir())';"
        "out = subprocess.check_output([sys.executable, '-c', child], text=True);"
        "assert out.strip() == str(d) and d.is_dir();"
        "print(d)"
    )
    proc = _python(code, TMPDIR=str(tmp_path))
    out, _ = proc.communicate()
    assert proc.returncode == 0
    assert Path(out.strip()).parent == tmp_path
    assert not Path(out.strip()).exists()


def test_sigterm_runs_the_teardown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Python's default SIGTERM skips every ``finally``, which is where MPS is
    stopped and the compute mode restored."""
    released: list[int] = []
    monkeypatch.setattr(
        campaign, "_release_gpu", lambda gpu, mode: released.append(gpu)
    )
    proc = _python(
        "import time; from fugue.core.cli import _exit_on_sigterm\n"
        "_exit_on_sigterm()\n"
        "try:\n"
        "    print('ready', flush=True); time.sleep(60)\n"
        "finally:\n"
        "    print('cleaned', flush=True)\n"
    )
    assert proc.stdout is not None
    # Importing the CLI may warn first, e.g. that nothing is profiled yet.
    assert any(line.strip() == "ready" for line in proc.stdout)
    code = campaign._terminate(proc, 1, None, grace=30)
    assert code == 128 + signal.SIGTERM
    assert proc.stdout.read().strip() == "cleaned"
    assert released == [1]


def test_a_cell_that_ignores_sigterm_is_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign, "_release_gpu", lambda gpu, mode: None)
    proc = _python(
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('ready', flush=True); time.sleep(60)"
    )
    assert proc.stdout is not None
    proc.stdout.readline()
    assert campaign._terminate(proc, 0, None, grace=0.5) == -signal.SIGKILL


def test_a_second_interrupt_still_kills_and_releases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It escaped from the wait, and the hung cell kept the GPU."""
    released: list[int] = []
    monkeypatch.setattr(
        campaign, "_release_gpu", lambda gpu, mode: released.append(gpu)
    )
    proc = _python(
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('ready', flush=True); time.sleep(60)"
    )
    assert proc.stdout is not None
    proc.stdout.readline()
    wait = proc.wait

    def interrupted(timeout: float | None = None) -> int:
        if timeout is not None:
            raise KeyboardInterrupt
        return wait()

    monkeypatch.setattr(proc, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        campaign._terminate(proc, 2, None)
    assert proc.returncode == -signal.SIGKILL
    assert released == [2]


def test_workers_do_not_outlive_the_group() -> None:
    from fugue.core.executors.mps import _stop_workers

    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=time.sleep, args=(60,)) for _ in range(2)]
    for worker in workers:
        worker.start()
    _stop_workers(workers)
    assert not any(worker.is_alive() for worker in workers)


@pytest.mark.parametrize(
    ("scratch", "own"),
    [
        ("/tmp/fugue_123456", True),
        ("/var/folders/1s/" + "x" * 40 + "/T/fugue_1", False),
    ],
)
def test_rays_sockets_fit_in_their_path(
    monkeypatch: pytest.MonkeyPatch, scratch: str, own: bool
) -> None:
    from fugue.helpers.runtime_env import ray_session_dir

    monkeypatch.setenv("FUGUE_SCRATCH_DIR", scratch)
    path = str(ray_session_dir())
    assert path.startswith(scratch) is own
    session = "/session_2026-12-12_00-57-03_053051_1234567/sockets/plasma_store"
    assert len(path + session) <= 103
