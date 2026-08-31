"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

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
