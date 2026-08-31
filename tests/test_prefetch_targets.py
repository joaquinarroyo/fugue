"""What `fugue prefetch` decides to download.

Two literal lists used to say it — one named after a pair of experiment ids —
so a dataset of your own was never prefetched, and somebody who does not use
CIFAR downloaded 340 MB of it anyway.
"""

from __future__ import annotations

from fugue.helpers.prefetch import datasets_for


def test_the_targets_come_from_the_experiments() -> None:
    every = datasets_for()
    assert "cal_housing" in every  # E05/E06
    assert "imagenette" in every  # E17
    assert "flowers102" not in every  # registered, used by nothing


def test_a_selection_narrows_it_to_what_those_need() -> None:
    assert datasets_for(["E05"]) == ["cal_housing"]


def test_the_selection_takes_the_same_ranges_as_fugue_run() -> None:
    assert datasets_for(["E05:E06"]) == ["cal_housing"]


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
