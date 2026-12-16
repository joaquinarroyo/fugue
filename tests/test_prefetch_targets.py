"""What `fugue prefetch` decides to download.

Two literal lists used to say it — one named after a pair of experiment ids —
so a dataset of your own was never prefetched, and somebody who does not use
CIFAR downloaded 340 MB of it anyway.
"""

from __future__ import annotations

from fugue.helpers.prefetch import datasets_for


def test_the_targets_come_from_the_experiments() -> None:
    every = datasets_for()
    assert "mnist" in every  # demo-cv
    assert "cifar10" in every  # demo-ensemble
    assert "cifar100" in every  # E03, from the test catalogue


def test_a_selection_narrows_it_to_what_those_need() -> None:
    assert datasets_for(["demo-cv"]) == ["mnist"]


def test_the_selection_takes_the_same_ranges_as_fugue_run() -> None:
    assert datasets_for(["demo-ensemble:demo-hpo"]) == ["cifar10", "mnist"]


def test_an_experiment_of_your_own_is_included(monkeypatch) -> None:
    from fugue.helpers.registries import Registries

    monkeypatch.setitem(
        Registries.RUNS,
        "Z01",
        {
            "type": "ensemble",
            "model": "mine",
            "dataset": "my_data",
            "committee_size": 2,
        },
    )
    assert "my_data" in datasets_for()


# ── Declared files ───────────────────────────────────────────────────────────


def test_the_cifar_tarballs_are_declared_by_their_datasets() -> None:
    """The mirror table lives with the dataset, not in prefetch: a dataset of
    yours declares its own files the same way."""
    from fugue.helpers.registries import DOWNLOADS

    (cifar10,) = DOWNLOADS["cifar10"]
    assert cifar10.filename == "cifar-10-python.tar.gz"
    assert cifar10.md5 == "c58f30108f718f92721af3b95e74349a"
    assert cifar10.urls[-1].startswith("https://www.cs.toronto.edu/")
    assert "mnist" not in DOWNLOADS


def test_a_dataset_declares_its_downloads_when_it_registers(monkeypatch) -> None:
    from fugue.helpers.registries import (
        DATASETS,
        DOWNLOADS,
        Download,
        register_dataset,
    )

    monkeypatch.setattr(DATASETS, "_entries", dict(DATASETS._entries))
    monkeypatch.setattr("fugue.helpers.registries.DOWNLOADS", dict(DOWNLOADS))
    from fugue.helpers import registries

    file = Download("mine.bin", "0" * 32, ("https://example.org/mine.bin",))

    @register_dataset("Mine", downloads=(file,))
    def _load(root, download):  # pragma: no cover - never called
        raise AssertionError

    assert registries.DOWNLOADS["mine"] == (file,)


def test_fetch_tries_the_mirrors_in_order_and_keeps_a_verified_file(
    monkeypatch, tmp_path
) -> None:
    """A mirror that fails is skipped; the file is kept only with its MD5."""
    import hashlib
    import subprocess

    from fugue.helpers import prefetch, registries
    from fugue.helpers.registries import DATASETS, Download

    payload = b"the real bytes"
    file = Download(
        "sub/data.bin",
        hashlib.md5(payload).hexdigest(),
        ("https://down.example/data.bin", "https://up.example/data.bin"),
    )
    monkeypatch.setattr(DATASETS, "_entries", dict(DATASETS._entries))
    DATASETS.register("mirrored", "builtins:print")
    monkeypatch.setattr(registries, "DOWNLOADS", {"mirrored": (file,)})
    monkeypatch.setattr(prefetch.shutil, "which", lambda name: None)
    tried: list[str] = []

    def fake_run(cmd, check):
        url = cmd[-1]
        tried.append(url.split("/")[2])
        if "down.example" in url:
            raise subprocess.CalledProcessError(22, cmd)
        target = cmd[cmd.index("-o") + 1]
        with open(target, "wb") as fh:
            fh.write(payload)

    monkeypatch.setattr(prefetch.subprocess, "run", fake_run)
    prefetch.fetch_downloads("mirrored", tmp_path)

    assert tried == ["down.example", "up.example"]
    assert (tmp_path / "sub" / "data.bin").read_bytes() == payload
