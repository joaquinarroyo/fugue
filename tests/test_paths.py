"""Tests for helpers.paths — environment-overridable locations."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import paths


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
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "site-packages")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    assert paths.registry_dir() == tmp_path / "share" / "fugue"


def test_without_xdg_it_is_the_conventional_place(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(paths.REGISTRY_DIR_ENV, raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "site-packages")
    assert paths.registry_dir() == Path.home() / ".local" / "share" / "fugue"


def test_the_override_still_wins_either_way(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(paths.REGISTRY_DIR_ENV, str(tmp_path / "mine"))
    assert paths.registry_dir() == (tmp_path / "mine").resolve()
