"""The seven things a review of the schema work found, one test each.

Every one of them fails quietly: a value written under a name nothing reads, a
plugin silently not loaded, a run attributed to the wrong executor. None would
have surfaced as an error.
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fugue.helpers import artifacts, paths
from fugue.helpers.artifacts import ArtifactManager
from fugue.strategies import catalog as reg
from fugue.strategies.base import Dispatcher

REPO = Path(__file__).resolve().parent.parent


# ── A runs directory written before the rename ───────────────────────────────


def test_a_csv_with_the_old_column_name_is_upgraded_not_ignored(
    tmp_path, monkeypatch, capsys
) -> None:
    """The old header is not a subset of the new schema, so the "unknown
    columns — respect the file" branch used to win: the new row was written
    under a name the file does not have, dropped on the way out, and blank in
    the column every reader reads. Every ablation run on a VM or in somebody
    else's runs directory would have lost its signature, and ``--resume``
    would have matched nothing.
    """
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    old = tmp_path / "master_groups.csv"
    with old.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["group_id", "executor", "unn_features"])
        writer.writeheader()
        writer.writerow(
            {
                "group_id": "unn_abc",
                "executor": "unified_model",
                "unn_features": "vf:1,s:1,fl:0",
            }
        )

    ArtifactManager.append_group(
        {
            "group_id": "unified_model_def",
            "executor": "unified_model",
            "features": "vf:0,s:0,fl:0",
        },
        [],
    )

    rows = list(csv.DictReader(old.open(newline="")))
    assert [r["features"] for r in rows] == ["vf:1,s:1,fl:0", "vf:0,s:0,fl:0"]
    assert "unn_features" not in rows[0]
    assert list(tmp_path.glob("*.bak")), "upgrading must leave a backup"
    assert "unn_features -> features" in capsys.readouterr().out


# ── Plugins loaded from a file ───────────────────────────────────────────────


def _load(monkeypatch, *paths_: Path) -> None:
    from fugue.helpers import registry

    monkeypatch.setenv(registry.PLUGINS_ENV, ",".join(str(p) for p in paths_))
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "_loaded_files", set())
    registry.load_plugins(force=True)


def test_two_plugins_with_the_same_basename_both_load(tmp_path, monkeypatch) -> None:
    """Keyed on the basename, the second was silently a no-op — and
    ``--exec mine`` then failed pointing at the wrong thing."""
    marks = tmp_path / "marks.txt"
    plugins = []
    for folder in ("a", "b"):
        d = tmp_path / folder
        d.mkdir()
        p = d / "plugin.py"
        p.write_text(f"open({str(marks)!r}, 'a').write({folder!r})")
        plugins.append(p)

    _load(monkeypatch, *plugins)
    assert marks.read_text() == "ab"


def test_a_plugin_named_after_a_real_package_does_not_shadow_it(
    tmp_path, monkeypatch
) -> None:
    """Claiming the bare name in sys.modules would hand every later
    ``import csv`` in the process the plugin instead."""
    import csv as real_csv

    plugin = tmp_path / "csv.py"
    plugin.write_text("MARKER = 'the plugin'")
    _load(monkeypatch, plugin)

    import csv as after

    assert after is real_csv
    assert not hasattr(after, "MARKER")


def test_the_same_file_is_not_executed_twice(tmp_path, monkeypatch) -> None:
    """A plugin naming its own class as an import target made the target
    resolution re-run every registration."""
    marks = tmp_path / "count.txt"
    plugin = tmp_path / "counted.py"
    plugin.write_text(f"open({str(marks)!r}, 'a').write('x')")

    from fugue.helpers import registry

    _load(monkeypatch, plugin)
    registry.load_plugins(force=True)
    assert marks.read_text() == "x"


# ── A slug belongs to a spec ─────────────────────────────────────────────────


def test_two_specs_sharing_a_class_keep_their_own_slugs(monkeypatch) -> None:
    """Registering a preconfigured variant beside the executor it wraps is the
    natural way to do it. Deriving the slug from the class alone gave both the
    same name, so the variant's runs were recorded as the other's."""
    from fugue.strategies.ray import RayDispatcher

    class RayAsha(reg.Strategy):
        slug = "ray_asha"
        label = "Ray (ASHA)"
        dispatcher = "fugue.strategies.ray:RayDispatcher"
        trainer = "fugue.strategies.ray:RayTrainer"
        supports_scheduler = True
        options = {"scheduler": {"asha": "ASHA"}}
        records = ("scheduler",)

    monkeypatch.setitem(reg.STRATEGIES._entries, "ray_asha", RayAsha)

    built = reg.build_dispatcher("ray_asha")
    assert isinstance(built, RayDispatcher)
    assert built.slug == "ray_asha"
    assert built.new_group_id().startswith("ray_asha_")


def test_an_executor_built_directly_still_knows_its_slug() -> None:
    from fugue.strategies.sequential import SequentialDispatcher

    assert SequentialDispatcher().slug == "seq"


# ── What reaches the CSV ─────────────────────────────────────────────────────


def test_a_column_the_executor_does_not_declare_is_refused() -> None:
    """A named parameter caught a typo; ``**recorded`` did not, and the column
    came out blank for a whole campaign with no error anywhere."""
    with pytest.raises(TypeError, match="does not declare"):
        Dispatcher._build_group_metrics(
            "g1",
            "ray",
            [],
            T_group=1.0,
            K=1,
            gpu_group={},
            eff_parallel=1,
            effective_nw=0,
            schedular="asha",  # codespell:ignore
        )


def test_a_recorded_zero_is_written_not_blanked(tmp_path, monkeypatch) -> None:
    """``or ""`` turned a recorded 0 or False into an empty cell."""
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))

    class Counter(reg.Strategy):
        slug = "counter"
        label = "Counter"
        dispatcher = "x:Y"
        trainer = "fugue.strategies.sequential:SequentialTrainer"
        records = ("shards",)

    monkeypatch.setitem(reg.STRATEGIES._entries, "counter", Counter)

    ArtifactManager.append_group(
        {"group_id": "counter_1", "executor": "counter", "shards": 0}, []
    )
    row = next(csv.DictReader((tmp_path / "master_groups.csv").open(newline="")))
    assert row["shards"] == "0"


def test_the_schema_is_read_when_the_row_is_written(monkeypatch) -> None:
    """It was a snapshot taken at import, so a plugin that imports this module
    before registering its executor froze the schema without its column."""

    class Late(reg.Strategy):
        slug = "late"
        label = "Late"
        dispatcher = "x:Y"
        trainer = "fugue.strategies.sequential:SequentialTrainer"
        records = ("late_col",)

    monkeypatch.setitem(reg.STRATEGIES._entries, "late", Late)
    assert "late_col" in artifacts._group_columns()


def test_the_documented_header_is_still_the_written_one() -> None:
    """`fugue` writes what AGENTS.md says it writes — checked here too because
    the schema now moves when somebody registers an executor.

    The count comes from the document rather than being written out again
    here: two hand-maintained copies of the same number drift, and the one
    that is wrong is whichever nobody reads.
    """
    documented = re.search(
        r"\*\*master_groups\.csv\*\* \((\d+)\)", (REPO / "AGENTS.md").read_text()
    )
    assert documented, "AGENTS.md does not document master_groups.csv's header"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from fugue.helpers.artifacts import GROUP_COLUMNS; print(len(GROUP_COLUMNS))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert int(proc.stdout.strip()) == int(documented.group(1))
