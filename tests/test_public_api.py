"""``fugue.api``: the one module a plugin imports.

Each name must be the object defined where it lives (no wrapper that can
drift), the module must stay torch-free to import, and the shipped plugins
must use it rather than the package's internal layout.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import fugue.api as api

REPO = Path(__file__).resolve().parent.parent

#: Where each public name is defined.
DEFINED_IN = {
    "DATASETS": "fugue.helpers.registries",
    "MODELS": "fugue.helpers.registries",
    "declare_downloads": "fugue.helpers.registries",
    "data_dir": "fugue.helpers.paths",
    "offline": "fugue.helpers.paths",
    "dataset_missing": "fugue.helpers.datasets",
    "torchvision_split": "fugue.helpers.datasets",
    "DEFAULT_SAFETY": "fugue.helpers.safety",
    "DatasetBundle": "fugue.helpers.registries",
    "Dispatcher": "fugue.strategies.base",
    "Download": "fugue.helpers.registries",
    "Features": "fugue.core.options",
    "Flag": "fugue.core.options",
    "GPUMonitor": "fugue.helpers.hardware",
    "JobSpec": "fugue.training.trainer",
    "OptimizerSpec": "fugue.helpers.optimizers",
    "RunContext": "fugue.strategies.base",
    "RunOptions": "fugue.core.options",
    "SplitSpec": "fugue.helpers.splitting",
    "Strategy": "fugue.strategies.catalog",
    "TaskSpec": "fugue.helpers.tasks",
    "TemplateRule": "fugue.strategies.unified_model",
    "Trainer": "fugue.training.trainer",
    "Unit": "fugue.training.trainer",
    "UnitOptions": "fugue.training.trainer",
    "WorkloadStrategy": "fugue.core.workloads",
    "register_dataset": "fugue.helpers.registries",
    "register_experiment": "fugue.helpers.experiments",
    "register_model": "fugue.helpers.registries",
    "register_optimizer": "fugue.helpers.optimizers",
    "register_split": "fugue.helpers.splitting",
    "register_strategy": "fugue.strategies.catalog",
    "register_task": "fugue.helpers.tasks",
    "register_template_rule": "fugue.strategies.unified_model",
    "register_workload": "fugue.core.workloads",
}


def test_the_public_names_are_the_ones_listed() -> None:
    assert sorted(api.__all__) == sorted(DEFINED_IN)


@pytest.mark.parametrize("name", sorted(DEFINED_IN))
def test_each_name_is_the_object_where_it_is_defined(name: str) -> None:
    import importlib

    assert getattr(api, name) is getattr(
        importlib.import_module(DEFINED_IN[name]), name
    )


def test_an_unknown_name_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no_such_thing"):
        api.no_such_thing  # noqa: B018


def test_importing_the_api_costs_no_torch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fugue.api; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


@pytest.mark.parametrize("path", ["examples/plugin.py", "tests/smoke_plugin.py"])
def test_the_shipped_plugins_import_fugue_only_through_the_api(path: str) -> None:
    tree = ast.parse((REPO / path).read_text())
    modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert {m for m in modules if m.startswith("fugue")} == {"fugue.api"}


def _run(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    import os

    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO,
        env={**os.environ, **env},
    )


def test_a_plugins_experiment_is_in_the_catalogue_read_first(tmp_path: Path) -> None:
    """A library caller that reads ``Registries.RUNS`` before anything else
    looked a name up still sees what the plugins register."""
    plugin = tmp_path / "lab.py"
    plugin.write_text(
        "from fugue.api import register_experiment\n"
        "register_experiment('lab-x', {'type': 'ensemble', 'model': 'mlp',"
        " 'dataset': 'mnist', 'committee_size': 2, 'batch_size': 8,"
        " 'epochs': 1, 'lr': 0.1})\n"
    )
    proc = _run(
        "from fugue.helpers.registries import Registries; "
        "print('lab-x' in Registries.RUNS)",
        {"FUGUE_PLUGINS": str(plugin)},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "True"


def test_an_experiment_registered_after_the_catalogue_resolved_joins_it() -> None:
    proc = _run(
        "from fugue.helpers.registries import Registries\n"
        "cfg = dict(Registries.RUNS['demo-cv'])\n"
        "from fugue.api import register_experiment\n"
        "register_experiment('late-one', cfg)\n"
        "print('late-one' in Registries.RUNS)\n",
        {"FUGUE_PLUGINS": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "True"
