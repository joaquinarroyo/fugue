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
from fugue.helpers.artifacts import RunRecord
from fugue.strategies import build_dispatcher
from fugue.strategies import catalog as reg

REPO = Path(__file__).resolve().parent.parent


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
        build_dispatcher("ray").aggregate(
            [],
            group_id="g1",
            T_group=1.0,
            K=1,
            gpu_group={},
            units=1,
            workers=0,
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

    RunRecord(
        {"group_id": "counter_1", "executor": "counter", "shards": 0}, []
    ).write_group()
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
    """`fugue` writes what the docs say it writes — checked here too because
    the schema now moves when somebody registers an executor.

    The count comes from the document rather than being written out again
    here: two hand-maintained copies of the same number drift, and the one
    that is wrong is whichever nobody reads.
    """
    columns_md = REPO / "skills" / "fugue-results" / "references" / "columns.md"
    documented = re.search(
        r"\*\*master_groups\.csv\*\* \((\d+)\)", columns_md.read_text()
    )
    assert documented, "columns.md does not document master_groups.csv's header"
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


# ── Review of the redesign (#88–#96) ─────────────────────────────────────────


def test_a_record_must_map_columns_to_values() -> None:
    from fugue.helpers.experiments import recorded_fields

    assert recorded_fields({"record": {"size": "medium"}}) == {"size": "medium"}
    with pytest.raises(ValueError, match="must map column to value"):
        recorded_fields({"record": ["size"]})


@pytest.mark.parametrize("column", ["K", "T_group", "scheduler", "gpu_name"])
def test_a_record_cannot_overwrite_a_column_the_tool_writes(column: str) -> None:
    from fugue.helpers.experiments import recorded_fields

    with pytest.raises(ValueError, match="cannot name columns the tool writes"):
        recorded_fields({"record": {column: "x"}})


def test_strategy_slugs_are_matched_exactly() -> None:
    """A slug is the `executor` column; `--exec MP` must not record `mp`
    under a cell that says `MP`, which --resume would never find."""
    from fugue.strategies.catalog import STRATEGIES

    assert "mp" in STRATEGIES
    assert "MP" not in STRATEGIES


def test_a_csv_with_the_old_features_column_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "master_groups.csv"
    path.write_text("group_id,unn_features\ng1,vf:1\n")
    with pytest.raises(ValueError, match="unn_features"):
        artifacts._sync_header(path, ["group_id", "features"])
    assert path.read_text() == "group_id,unn_features\ng1,vf:1\n"


def test_the_old_features_column_is_refused_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found when the group row was written, it cost the trained cell; the
    runner, the campaign and `fugue validate` all check it first now."""
    from fugue.core import campaign
    from fugue.core.campaign import Matrix
    from fugue.core.options import RunOptions
    from fugue.helpers import paths

    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path))
    artifacts.refuse_old_results()  # nothing there yet: nothing to refuse
    (tmp_path / "master_groups.csv").write_text("group_id,unn_features\n")
    with pytest.raises(ValueError, match="unn_features"):
        artifacts.refuse_old_results()

    def no_cell(*a: object, **k: object) -> None:
        raise AssertionError("a cell ran")

    monkeypatch.setattr(campaign.subprocess, "Popen", no_cell)
    cells = [RunOptions(exp="demo-ensemble", executor="seq")]
    assert campaign.run_matrix(Matrix(cells=cells)) == 2
