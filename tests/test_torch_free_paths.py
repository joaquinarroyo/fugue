"""The paths that must not import torch, checked by actually importing them.

Three modules document this invariant — ``core/executors/__init__.py``,
``core/commands.py`` and ``figs/plotter.py`` — and nothing enforced it. Both
ways of breaking it are quiet: the code still works, it just costs a second
and a few hundred MB of resident memory per invocation, on the paths that
render figures and list what is available.

Each check runs in a fresh interpreter, because the rest of this suite imports
torch long before these tests run.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _torch_free(snippet: str) -> tuple[bool, str]:
    """Run ``snippet`` in a fresh interpreter; report whether torch got loaded."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys\n{snippet}\nprint('torch' in sys.modules)"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip() == "True", proc.stderr


def test_reading_the_executor_table_costs_no_torch() -> None:
    loaded, _ = _torch_free(
        "from fugue.core.executors import executor_labels, executor_colors\n"
        "executor_labels(); executor_colors()"
    )
    assert not loaded


def test_resolving_an_executors_features_costs_no_torch() -> None:
    """``fugue run`` builds its parser from these, the campaign expands sweeps
    with them, and ``figs`` names the rungs by them — none of which should pay
    for the executor's implementation."""
    loaded, _ = _torch_free(
        "from fugue.core.executors import get_executor, sweep_names\n"
        "sweep_names(); get_executor('unified_model').features()"
    )
    assert not loaded


def test_sizing_an_experiment_costs_no_torch() -> None:
    """``get_k`` runs for every row of every table and every ablation label."""
    loaded, _ = _torch_free(
        "from fugue.figs.gen_tables import get_k\n"
        "assert get_k({'type': 'ensemble', 'committee_size': 3}) == 3"
    )
    assert not loaded


def test_the_figure_modules_import_without_torch() -> None:
    loaded, _ = _torch_free(
        "import fugue.figs.gen_tables, fugue.figs.plotter, fugue.figs.gen_all_plots\n"
        "import fugue.figs.comparisons, fugue.figs.gen_comparison, fugue.figs.studies.ablation"
    )
    assert not loaded


def test_the_command_dispatcher_imports_without_torch() -> None:
    """``fugue --help`` and ``fugue plots`` must not pay for the training stack."""
    loaded, _ = _torch_free("import fugue.core.commands")
    assert not loaded
