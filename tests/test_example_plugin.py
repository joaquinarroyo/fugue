"""The documented extension surface, exercised end to end on CPU.

``examples/plugin.py`` registers a model, a dataset, a workload and an executor
from outside the package, using only what the README tells a plugin author to
use. This runs it: `fugue list`, `fugue validate`, and a real `fugue run` whose
jobs train on a synthetic dataset for one epoch.

It is a contract test, not a benchmark. What it protects is the promise that
somebody else's executor reaches the CLI, the campaign, and both CSVs without
editing anything here — the kind of break that otherwise surfaces in another
repository, months later.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "examples" / "plugin.py"

# Load in the training thread itself. Without a measured profile the layout
# falls back to "everything at once with `workers_for_concurrency(K)` workers",
# which on the two-vCPU runner is four threads each forking a DataLoader worker
# — the deadlock `core/campaign.py` describes, a worker inheriting a lock held
# by the thread that forked it. It hung past the five-minute timeout on
# 2026-09-04 and it is not what this test is here to prove: the dataset is
# synthetic and already in memory, so a worker buys nothing, and the contract
# under test is that a plugin's executor reaches the CLI and both CSVs.
NO_FORKED_LOADERS = ("--num-workers", "0")


def _fugue(*args: str, runs: Path, extra_env: dict[str, str] | None = None):
    env = {
        **os.environ,
        "FUGUE_PLUGINS": str(PLUGIN),
        "FUGUE_EXPERIMENTS_DIR": str(REPO / "examples"),
        "FUGUE_RUNS_DIR": str(runs),
        # Nothing to fetch — the example's dataset is synthetic — and an
        # attempted download would make this test need the network.
        "FUGUE_OFFLINE": "1",
        **(extra_env or {}),
    }
    return subprocess.run(
        [sys.executable, "-m", "fugue.core.commands", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
    )


def test_the_example_plugin_is_listed_and_validates(tmp_path: Path) -> None:
    listed = _fugue("list", runs=tmp_path)
    assert listed.returncode == 0, listed.stderr
    assert "X01" in listed.stdout
    assert "learning_curve" in listed.stdout

    validated = _fugue("validate", runs=tmp_path)
    # Unprofiled is a warning, not a failure: a plugin's (model, dataset) has no
    # measured profile until somebody runs `fugue profile` for it.
    assert validated.returncode == 0, validated.stdout + validated.stderr


def test_the_example_executor_and_workload_run_and_record(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    assert torch  # the example trains for real; without torch there is nothing to run

    done = _fugue(
        "run", "--exp", "X01", "--exec", "threads", *NO_FORKED_LOADERS, runs=tmp_path
    )
    assert done.returncode == 0, done.stdout + done.stderr

    groups = list(csv.DictReader((tmp_path / "master_groups.csv").open()))
    assert len(groups) == 1
    row = groups[0]
    assert row["executor"] == "threads"
    assert row["K"] == "4"
    # The column the plugin's switches declare, with the signature computed
    # from that declaration rather than written out by the strategy.
    assert row["features"] == "ts:1"

    jobs = list(csv.DictReader((tmp_path / "master_individual.csv").open()))
    assert len(jobs) == 4
    # The workload's own column: which point of the curve each job is. Without
    # it the fraction would survive only inside job_id, as text.
    assert sorted(j["train_fraction"] for j in jobs) == ["0.25", "0.5", "0.75", "1.0"]
    # And the executor's own per-job column.
    assert sorted(j["thread_slot"] for j in jobs) == ["0", "1", "2", "3"]
    # The columns of the plugin's callback, and the group column its
    # aggregate derives from them.
    slowest = [float(j["epoch_slowest_s"]) for j in jobs]
    assert all(float(j["epoch_fastest_s"]) <= s for j, s in zip(jobs, slowest))
    assert float(row["slowest_epoch_s"]) == max(slowest)
    # train_frac is a dimension of every split now, so it is recorded for every
    # run, plugin or not.
    assert sorted(j["train_frac"] for j in jobs) == ["0.25", "0.5", "0.75", "1.0"]


def test_a_switch_declared_by_the_plugin_expands_into_cells(tmp_path: Path) -> None:
    """The campaign expands a switch it knows nothing about.

    Two values, two rows, two signatures — and the flag that reproduces each
    one is built from the declaration, so a child process gets what its cell
    says.
    """
    pytest.importorskip("torch")
    done = _fugue(
        "run",
        "--exp",
        "X01",
        "--exec",
        "threads",
        "--features",
        "ts:0",
        "ts:1",
        *NO_FORKED_LOADERS,
        runs=tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr

    groups = list(csv.DictReader((tmp_path / "master_groups.csv").open()))
    assert sorted(g["features"] for g in groups) == ["ts:0", "ts:1"]
