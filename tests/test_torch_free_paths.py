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


def test_building_the_run_parser_costs_no_torch() -> None:
    """A parser is a list of what may be asked for, and every registry it reads
    is torch-free by design. It was not: ``build_parser`` lived beside the
    runner, so printing the flags of ``fugue run`` imported torch — 1.5 s and
    ~400 MB to write a page of text, paid again by every test that asks the
    parser what it accepts."""
    loaded, _ = _torch_free(
        "from fugue.core.parser import build_parser\nbuild_parser()"
    )
    assert not loaded


def test_asking_run_for_its_help_costs_no_torch() -> None:
    """The same thing through the door a user actually opens: the dispatcher,
    the sub-command table, and the argv it forwards."""
    loaded, _ = _torch_free(
        "import contextlib\n"
        "from fugue.core.commands import main\n"
        "with contextlib.redirect_stdout(None), contextlib.suppress(SystemExit):\n"
        "    main(['run', '--help'])"
    )
    assert not loaded


def test_the_other_sub_commands_answer_for_themselves_without_torch() -> None:
    """``prefetch`` and ``simulate`` reach the registry once they have work to
    do, and not to describe themselves. ``profile`` is left out on purpose: it
    is a profiler, torch is its subject matter, and its parser is not worth
    prising out of it."""
    for command in ("prefetch", "simulate"):
        loaded, err = _torch_free(
            "import contextlib\n"
            "from fugue.core.commands import main\n"
            "with contextlib.redirect_stdout(None), contextlib.suppress(SystemExit):\n"
            f"    main(['{command}', '--help'])"
        )
        assert not loaded, f"fugue {command} --help imported torch\n{err}"


def test_listing_the_tasks_costs_no_torch() -> None:
    """``--task`` prints its choices out of the task registry, which is a table
    of three names; the kernels behind them are torch and load when a task is
    asked for by :func:`get_task`."""
    loaded, _ = _torch_free(
        "from fugue.helpers.tasks import task_slugs\n"
        "assert task_slugs()[0] == 'classification'"
    )
    assert not loaded


def test_listing_the_optimizers_costs_no_torch() -> None:
    """Same rule one registry over: ``optim.SGD`` is torch, so the built-ins
    are named by path and resolved by :func:`get_optimizer`. A plugin that
    registers an optimizer of its own imports this module to do it, which is
    why it matters that the module is cheap."""
    loaded, _ = _torch_free(
        "from fugue.helpers.optimizers import optimizer_slugs\n"
        "assert optimizer_slugs() == ['sgd', 'adam', 'adamw']"
    )
    assert not loaded
