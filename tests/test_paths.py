"""Tests for helpers.paths — environment-overridable locations."""

from __future__ import annotations

from pathlib import Path

import pytest

from fugue.helpers import paths


def test_defaults_live_under_the_repo() -> None:
    assert paths.data_dir() == paths.REPO_ROOT / "data"
    assert paths.runs_dir() == paths.REPO_ROOT / "runs"
    assert paths.registry_dir() == paths.REPO_ROOT / "registry"
    assert paths.figs_dir() == paths.REPO_ROOT / "figs"


def test_registry_and_figs_dirs_are_overridable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both used to be hardcoded, which broke the installed console scripts:
    renders landed in whatever directory the shell was in, and the registry was
    read from a CWD-relative path that only exists inside the checkout."""
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path / "reg"))
    monkeypatch.setenv(paths.FIGS_DIR_ENV, str(tmp_path / "out"))
    assert paths.registry_dir() == (tmp_path / "reg").resolve()
    assert paths.figs_dir() == (tmp_path / "out").resolve()


def test_env_overrides_data_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_ENV, str(tmp_path / "d"))
    monkeypatch.setenv(paths.RUNS_DIR_ENV, str(tmp_path / "r"))
    assert paths.data_dir() == (tmp_path / "d").resolve()
    assert paths.runs_dir() == (tmp_path / "r").resolve()


def test_relative_override_is_resolved_to_absolute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ray Tune chdirs per trial, so a relative root would miss the cache and
    re-download the dataset on every trial."""
    monkeypatch.setenv(paths.DATA_DIR_ENV, "some/relative/dir")
    assert paths.data_dir().is_absolute()


def test_blank_override_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(paths.DATA_DIR_ENV, "   ")
    assert paths.data_dir() == paths.REPO_ROOT / "data"


@pytest.mark.parametrize(
    ("value", "expected_offline"),
    [
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        ("", False),
    ],
)
def test_offline_flag_parsing(
    value: str, expected_offline: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(paths.OFFLINE_ENV, value)
    assert paths.offline() is expected_offline
    assert paths.downloads_enabled() is not expected_offline


def test_offline_defaults_to_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.OFFLINE_ENV, raising=False)
    assert paths.offline() is False


def test_a_checkout_keeps_the_registry_beside_the_code() -> None:
    """A clone carries the profiles measured for it."""
    assert paths.registry_dir() == paths.REPO_ROOT / "registry"


def test_an_installed_package_writes_to_the_user_data_dir(
    monkeypatch, tmp_path
) -> None:
    """Installed there is no pyproject.toml above `helpers`, and writing into
    site-packages puts your measurements where a reinstall wipes them and where
    two virtualenvs disagree about what you measured."""
    monkeypatch.delenv(paths.REGISTRY_DIR_ENV, raising=False)
    monkeypatch.setattr(paths, "IN_CHECKOUT", False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    assert paths.registry_dir() == tmp_path / "share" / "fugue"


def test_without_xdg_it_is_the_conventional_place(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(paths.REGISTRY_DIR_ENV, raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(paths, "IN_CHECKOUT", False)
    assert paths.registry_dir() == Path.home() / ".local" / "share" / "fugue"


def test_the_override_still_wins_either_way(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path / "mine"))
    assert paths.registry_dir() == (tmp_path / "mine").resolve()


# ── Installed, nothing may land next to the code ─────────────────────────────


def test_an_installed_package_never_writes_into_site_packages(
    monkeypatch, tmp_path
) -> None:
    """Found by installing the package and running it from another folder:
    three of the four roots resolved to site-packages, where a reinstall wipes
    them and two virtualenvs disagree about what you measured."""
    monkeypatch.setattr(paths, "IN_CHECKOUT", False)
    monkeypatch.setattr(paths, "_CWD", tmp_path / "work")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    for var in (
        paths.DATA_DIR_ENV,
        paths.RUNS_DIR_ENV,
        paths.FIGS_DIR_ENV,
        paths.REGISTRY_DIR_ENV,
    ):
        monkeypatch.delenv(var, raising=False)

    assert paths.runs_dir() == tmp_path / "work" / "runs"
    assert paths.figs_dir() == tmp_path / "work" / "figs"
    assert paths.data_dir() == tmp_path / "cache" / "fugue" / "data"
    assert paths.registry_dir() == tmp_path / "share" / "fugue"

    for resolved in (paths.runs_dir(), paths.figs_dir(), paths.data_dir()):
        assert "site-packages" not in str(resolved)


def test_a_checkout_keeps_everything_beside_itself(monkeypatch) -> None:
    """A clone carries its own results, datasets and profiles."""
    monkeypatch.setattr(paths, "IN_CHECKOUT", True)
    for var in (paths.DATA_DIR_ENV, paths.RUNS_DIR_ENV, paths.FIGS_DIR_ENV):
        monkeypatch.delenv(var, raising=False)
    assert paths.runs_dir() == paths.REPO_ROOT / "runs"
    assert paths.data_dir() == paths.REPO_ROOT / "data"
    assert paths.figs_dir() == paths.REPO_ROOT / "figs"


def test_the_working_directory_is_pinned_at_import() -> None:
    """Ray Tune chdirs per trial; a default recomputed later would send one
    trial's results somewhere else."""
    assert paths._CWD.is_absolute()
