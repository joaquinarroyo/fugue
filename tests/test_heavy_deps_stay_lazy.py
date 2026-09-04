"""The heavy dependencies must not be reached on the cheap paths.

``AGENTS.md`` states this as a deliberate asymmetry: the tests job used to
install with ``--no-deps`` so that ray, sklearn, transformers and datasets were
simply absent, and the suite proved nothing imports them at module level. That
install strategy was dropped, with a comment saying the property "belongs in a
test rather than in an install strategy, and until one exists the gate runs
against the real dependency set". This is that test, so the sentence stops
being true and the gate stops being missing.

Same shape as ``test_torch_free_paths.py``, which guards the same property for
torch: run the path in a fresh interpreter and ask what ended up in
``sys.modules``. Blocking the imports outright was tried and is wrong — torch's
dynamo probes for ``sklearn`` with ``find_spec`` without importing it, and a
blocker cannot tell a probe from an import.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: Everything a plain ``fugue list`` or a figure render must not pull in. Ray
#: alone is ~90 MB and several seconds to import; the three data ones drag
#: their own transitive trees behind them.
HEAVY = ("ray", "sklearn", "transformers", "datasets")

#: What the cheap paths are: reading what is registered, drawing figures, and
#: parsing a command line — none of which trains anything.
CHEAP_PATHS = {
    "the executor table": (
        "from fugue.core.executors import executor_labels, executor_colors\n"
        "executor_labels(); executor_colors()"
    ),
    "the workload table": (
        "from fugue.core.workloads import workload_slugs\nworkload_slugs()"
    ),
    "the figure package": "import fugue.figs.plotter",
    "the CLI parser": "from fugue.core.parser import build_parser\nbuild_parser()",
}


def _modules_after(snippet: str) -> set[str]:
    """Top-level modules resident after running *snippet* in a fresh interpreter."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys\n{snippet}\n"
            "print(' '.join(sorted({m.split('.')[0] for m in sys.modules})))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return set(proc.stdout.split())


@pytest.mark.parametrize("what", sorted(CHEAP_PATHS))
def test_cheap_paths_do_not_import_the_heavy_dependencies(what: str) -> None:
    loaded = _modules_after(CHEAP_PATHS[what]) & set(HEAVY)
    assert not loaded, f"{what} imports {sorted(loaded)} at module level"


def test_the_check_can_see_a_heavy_import() -> None:
    """A negative control: without it the assertions above prove nothing."""
    assert "ray" in _modules_after("import ray")
