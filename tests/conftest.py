"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make `src/` importable so `fugue.*` resolves in a bare clone, without an
# install. It used to be the repo root, which worked while the packages sat
# there; under the src layout that path contains no importable package and the
# whole suite fails at collection.
#
# CI installs the package anyway — the point there is to check the artifact
# that ships, not the source tree — so this is the fallback for `git clone &&
# pytest`, not the mechanism the gate relies on.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The test catalogue (see fixture_catalogue.py), registered the way a plugin
# registers its experiments. At import, so it is in place before any test reads
# the registry, and in `_REGISTERED` rather than in a cache a test can reset.
from fugue.helpers.experiments import register_experiment  # noqa: E402
from tests.fixture_catalogue import EXPERIMENTS  # noqa: E402

for _exp_id, _config in EXPERIMENTS.items():
    register_experiment(_exp_id, _config)


@pytest.fixture
def stub_group_clock(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The group's clock and device monitor stubbed out, so ``run_group`` runs
    anywhere. Returns the log the clock appends ``clock.start``/``clock.stop`` to."""
    from fugue.strategies.base import GroupClock

    log: list[str] = []
    monkeypatch.setattr(GroupClock, "start", lambda self: log.append("clock.start"))

    def stop(self: GroupClock) -> float:
        log.append("clock.stop")
        return 0.0

    monkeypatch.setattr(GroupClock, "stop", stop)
    monkeypatch.setattr(GroupClock, "summary", lambda self: {})
    monkeypatch.setattr(
        "fugue.helpers.hardware.GPUMonitor.__init__", lambda self, **k: None
    )
    return log
