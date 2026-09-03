"""Tests for figs.sizes — the VRAM a size class costs, read from the profiles.

The legends and the table headers used to carry "<100 MB/job", "~230", "~450"
as literals in the translation table. They are measurements of one suite on
one card, so they go stale silently: these tests pin the two properties that
made them worth removing — the number follows the profiles, and a GPU with no
profiles of its own claims nothing rather than borrowing another card's.
"""

from __future__ import annotations

import pytest

from fugue.figs import sizes
from fugue.helpers.gpu import gpu_key_from_name


@pytest.fixture
def profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two cards, so borrowing across them would be visible.

    The entries are budgets — the peak times a margin — which is what the
    profiler writes. Only the L4 one records what it measured, so both paths
    to the measurement are exercised.
    """
    monkeypatch.setattr(
        sizes,
        "all_profiles",
        lambda: {
            "nvidia-t4": {
                "mlp__cal_housing": {"vram_mb": 22, "margin": 1.1},
                "resnet18__cifar10": {"vram_mb": 229},
            },
            "nvidia-l4": {"resnet18__cifar10": {"vram_mb": 245, "vram_peak_mb": 223}},
        },
    )


REG = {
    "E01": {"model": "resnet18", "dataset": "cifar10", "type": "ensemble"},
    "E06": {"model": "mlp", "dataset": "cal_housing", "type": "ensemble"},
    "E99": {"model": "nothing", "dataset": "nowhere", "type": "ensemble"},
}


def test_a_class_of_one_model_states_its_figure(profiles: None) -> None:
    """229 is the budget; the peak behind it is 229/1.1, and that is what a
    figure legend claiming "MB/job" has to say."""
    assert sizes.vram_note(["E01"], "Tesla T4", REG) == "≈208 MB/job"


def test_a_class_spanning_models_states_the_span(profiles: None) -> None:
    """An average over models of different appetite is a number none of them has."""
    assert sizes.vram_note(["E01", "E06"], "Tesla T4", REG) == "20–208 MB/job"


def test_the_figure_follows_the_card_the_runs_came_from(profiles: None) -> None:
    """And a recorded measurement is used as it stands, not divided again."""
    assert sizes.vram_note(["E01"], "NVIDIA L4", REG) == "≈223 MB/job"


def test_a_profile_without_a_margin_assumes_the_default(profiles: None) -> None:
    """Profiles written before the margin was recorded came from the default,
    which is the campaign in this repository."""
    assert sizes.LEGACY_MARGIN == 1.1


def test_an_unprofiled_card_claims_nothing(profiles: None) -> None:
    """Never another GPU's numbers: profiles are namespaced by device."""
    assert sizes.vram_note(["E01"], "NVIDIA A100-SXM4-40GB", REG) == ""


def test_an_unprofiled_model_claims_nothing(profiles: None) -> None:
    assert sizes.vram_note(["E99"], "Tesla T4", REG) == ""


def test_an_experiment_only_half_profiled_is_left_out(
    profiles: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its span would be the span of whichever pairs happen to be measured,
    reported as the span of the class."""
    sizes._WARNED.clear()
    reg = {
        **REG,
        "E16": {
            "type": "multi_model",
            "models": [
                {"name": "resnet18", "dataset": "cifar10"},
                {"name": "xlm_roberta", "dataset": "sst2"},
            ],
        },
    }
    assert sizes.vram_note(["E16"], "Tesla T4", reg) == ""
    assert "E16" in capsys.readouterr().out


def test_the_rest_of_the_class_survives_one_partial_experiment(
    profiles: None, capsys: pytest.CaptureFixture[str]
) -> None:
    sizes._WARNED.clear()
    reg = {
        **REG,
        "E16": {
            "type": "multi_model",
            "models": [
                {"name": "xlm_roberta", "dataset": "sst2"},
            ],
        },
    }
    assert sizes.vram_note(["E01", "E16"], "Tesla T4", reg) == "≈208 MB/job"


def test_the_warning_is_printed_once(
    profiles: None, capsys: pytest.CaptureFixture[str]
) -> None:
    sizes._WARNED.clear()
    for _ in range(3):
        sizes.vram_note(["E99"], "Tesla T4", REG)
    assert capsys.readouterr().out.count("E99") == 1


def test_results_without_a_gpu_name_claim_nothing(profiles: None) -> None:
    assert sizes.vram_note(["E01"], None, REG) == ""


def test_the_tex_spelling_carries_the_same_figure(profiles: None) -> None:
    tex = sizes.vram_note_tex(["E01"], "Tesla T4", REG)
    assert "208" in tex and r"\emph{job}" in tex


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Tesla T4", "nvidia-t4"),
        ("NVIDIA L4", "nvidia-l4"),
        ("NVIDIA A100-SXM4-40GB", "nvidia-a100-sxm4-40gb"),
        ("NVIDIA GeForce RTX 4090", "nvidia-rtx-4090"),
    ],
)
def test_the_slug_is_the_one_the_profiler_writes(name: str, key: str) -> None:
    """The figures key profiles off the recorded name; the runtime, off the
    driver. Both go through this, so they cannot disagree about the bucket."""
    assert gpu_key_from_name(name) == key
