"""Tests for the lazy GPU-profile resolution in helpers.registries.

The behaviour under test is a startup deadlock: ``GPU_KEY``/``PROFILES`` used
to be evaluated in the class body, so on a GPU absent from ``ram_profiles.json``
merely *importing* ``helpers.registries`` raised.  ``profiling.profile_resources``
imports it too, so the profiler the error told you to run could not start, and
the framework was unusable on any unprofiled GPU with no way out.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator

import pytest

from fugue.helpers.registries import Registries


@pytest.fixture(autouse=True)
def clean_profile_cache() -> Iterator[None]:
    """Profiles are memoised on the metaclass; reset around each test."""
    Registries.reset_profile_cache()
    yield
    Registries.reset_profile_cache()


def _run_with_fake_gpu(gpu_key: str, body: str) -> subprocess.CompletedProcess[str]:
    """Run ``body`` in a fresh interpreter where the GPU reports as ``gpu_key``.

    A subprocess, not monkeypatch: the point is what happens at *import* time,
    and this module has already imported everything.
    """
    script = (
        "import warnings; warnings.filterwarnings('ignore')\n"
        "import fugue.helpers.hardware as hw\n"
        f"hw.HardwareInfo.get_gpu_key = staticmethod(lambda i=0: {gpu_key!r})\n"
    ) + body
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )


def test_importing_on_an_unprofiled_gpu_succeeds() -> None:
    result = _run_with_fake_gpu(
        "nvidia-a100",
        "import fugue.helpers.registries, fugue.core.cli, fugue.profiling.profile_resources\n"
        "print('imported')\n",
    )
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


def test_the_profiler_can_run_on_an_unprofiled_gpu() -> None:
    """The command the error message recommends must actually be reachable."""
    result = _run_with_fake_gpu(
        "nvidia-a100",
        "from fugue.profiling.profile_resources import main\n"
        "print('profiler entry point reachable')\n",
    )
    assert result.returncode == 0, result.stderr
    assert "reachable" in result.stdout


def test_reading_profiles_on_an_unprofiled_gpu_warns_and_returns_nothing() -> None:
    """No profiles is a warning, not a wall: the run goes ahead unestimated."""
    result = _run_with_fake_gpu(
        "nvidia-a100",
        "from fugue.helpers.registries import Registries\n"
        "print('PROFILES', Registries.PROFILES)\n",
    )
    assert result.returncode == 0, result.stderr
    assert "PROFILES {}" in result.stdout
    assert "nvidia-a100" in result.stdout
    assert "fugue profile" in result.stdout


def test_profiles_are_memoised() -> None:
    assert Registries.PROFILES is Registries.PROFILES


def test_profiles_are_the_active_gpu_slice() -> None:
    """The active bucket's pairs; its `_host` section is read through HOST."""
    from fugue.helpers.registries import HOST_KEY

    bucket = Registries.ALL_PROFILES.get(Registries.GPU_KEY, {})
    assert {k: v for k, v in bucket.items() if k != HOST_KEY} == Registries.PROFILES
    assert bucket.get(HOST_KEY, {}) == Registries.HOST


def test_reset_profile_cache_forces_re_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fugue.helpers import hardware

    monkeypatch.setattr(
        hardware.HardwareInfo, "get_gpu_key", staticmethod(lambda i=0: "nvidia-l4")
    )
    Registries.reset_profile_cache()
    assert Registries.GPU_KEY == "nvidia-l4"

    monkeypatch.setattr(
        hardware.HardwareInfo, "get_gpu_key", staticmethod(lambda i=0: "nvidia-t4")
    )
    assert Registries.GPU_KEY == "nvidia-l4"  # still cached
    Registries.reset_profile_cache()
    assert Registries.GPU_KEY == "nvidia-t4"
