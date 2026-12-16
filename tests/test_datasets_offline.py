"""Tests for offline / already-downloaded dataset support.

None of these touch the network: they assert that with downloads disabled a
loader fails fast, names the directory it looked in, and points at the
environment variables that control it — instead of torchvision's stock advice
to "use download=True", an argument the CLI never exposed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fugue.helpers import paths
from fugue.helpers.datasets import dataset_missing
from fugue.helpers.registries import Registries


@pytest.fixture
def offline_empty_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(paths.OFFLINE_ENV, "1")
    return tmp_path


@pytest.mark.parametrize("name", ["mnist", "cifar10", "cifar100"])
def test_offline_with_no_data_fails_with_a_useful_message(
    name: str, offline_empty_root: Path
) -> None:
    with pytest.raises(FileNotFoundError) as exc:
        Registries.get_dataset(name)
    message = str(exc.value)
    assert str(offline_empty_root) in message
    assert paths.DATA_DIR_ENV in message
    assert paths.OFFLINE_ENV in message


def test_offline_does_not_create_the_data_root(offline_empty_root: Path) -> None:
    """An offline run may point at a read-only mount; it must not try to write."""
    target = offline_empty_root / "nested" / "elsewhere"
    with pytest.raises(FileNotFoundError):
        Registries.get_dataset("mnist", root=str(target))
    assert not target.exists()


def test_download_flag_argument_overrides_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit download=False must win even with offline mode unset."""
    monkeypatch.setenv(paths.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(paths.OFFLINE_ENV, raising=False)
    with pytest.raises(FileNotFoundError):
        Registries.get_dataset("mnist", download=False)


def test_missing_error_names_the_path_and_the_knobs() -> None:
    err = dataset_missing("somedata", Path("/data/root"), "Expected /data/root/x.")
    text = str(err)
    assert "/data/root" in text
    assert "somedata" in text
    assert "Expected /data/root/x." in text
