"""Can a plugin reach the registries the tool advertises?

``strategies/catalog.py`` promises that "plugins loaded through
``$FUGUE_PLUGINS`` can register their own the same way". It was not true:
``load_plugins()`` fired only when somebody looked up a model or a dataset, and
every parser is built before that happens — so ``--exec mine`` came back as an
invalid choice while the module that registers it sat unimported. Nine
registries were built on that promise and a plugin could reach two.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

PLUGIN_SOURCE = "\n".join(
    [
        "from fugue.strategies.catalog import Strategy, register_strategy",
        "from fugue.core.workloads import WorkloadStrategy, register_workload",
        "from fugue.helpers.optimizers import OptimizerSpec, register_optimizer",
        "from fugue.helpers.experiments import register_experiment",
        "",
        "",
        "",
        "@register_strategy",
        "class Probe(Strategy):",
        '    slug = "probe_exec"',
        '    label = "Probe"',
        '    implementation = "x:Y"',
        '    trainer = "x:Z"',
        "",
        "",
        'register_optimizer(OptimizerSpec(slug="probe_optim",',
        "                                 build=lambda p, lr, **k: None))",
        'register_experiment("Z99", {"type": "ensemble", "model": "mlp",',
        '                            "dataset": "mnist", "committee_size": 2})',
        "",
        "",
        '@register_workload("probe_workload")',
        "class ProbeWorkload(WorkloadStrategy):",
        "    'A workload from a plugin.'",
        "",
        "    def generate_jobs(self, exp_id, **kwargs):",
        "        return []",
    ]
)


@pytest.fixture
def plugin(tmp_path) -> Path:
    path = tmp_path / "probe_plugin.py"
    path.write_text(PLUGIN_SOURCE)
    return path


def _fugue(*argv: str, plugin: Path | str | None = None) -> str:
    """Run a real ``fugue`` command, optionally with a plugin configured."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
    if plugin is not None:
        env["FUGUE_PLUGINS"] = str(plugin)
    proc = subprocess.run(
        [sys.executable, "-m", "fugue.core.commands", *argv],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout + proc.stderr


@pytest.mark.parametrize("registered", ["probe_exec", "probe_workload"])
def test_the_parser_offers_what_a_plugin_registered(plugin, registered) -> None:
    """--exec and --type list their choices, so a plugin's must be there."""
    assert registered in _fugue("run", "--help", plugin=plugin)


def test_a_plugin_optimizer_is_reachable(plugin) -> None:
    """--optimizer takes a free name rather than a choice list, so what
    matters is that the lookup resolves rather than that help lists it."""
    # The smoke plugin's synthetic data: a built-in dataset would download.
    out = _fugue(
        "run",
        "--model",
        "smoke_net",
        "--dataset",
        "smoke_clf",
        "--optimizer",
        "probe_optim",
        "--k",
        "1",
        "--epochs",
        "1",
        "--no-save-results",
        plugin=f"{plugin},{REPO / 'tests' / 'smoke_plugin.py'}",
    )
    assert "unknown optimizer" not in out


def test_a_plugin_experiment_is_listed(plugin) -> None:
    assert "Z99" in _fugue("list", plugin=plugin)


def test_nothing_leaks_in_when_no_plugin_is_configured() -> None:
    """The other half of the claim."""
    assert "probe_exec" not in _fugue("run", "--help")
