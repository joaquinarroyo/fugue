"""Shared pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

# Make project root importable so `helpers`/`experiments` resolve without install.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
