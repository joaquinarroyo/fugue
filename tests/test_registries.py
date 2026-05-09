"""Tests for helpers.registries — JSON loading + ModelSpec construction.

Only models that don't trigger network downloads (mlp, simplecnn, lenet) are
exercised; the rest require torchvision pretrained weights or HuggingFace.
"""

from __future__ import annotations

import pytest
import torch

from helpers.registries import MLP, ModelSpec, Registries, SimpleCNN


def test_runs_dict_contains_known_experiments() -> None:
    assert "E01" in Registries.RUNS
    spec = Registries.RUNS["E01"]
    assert "dataset" in spec
    assert "model" in spec
    assert "type" in spec


def test_profiles_loaded() -> None:
    assert isinstance(Registries.PROFILES, dict)
    assert len(Registries.PROFILES) > 0
    # Every profile entry must carry vram_mb + ram_mb
    for key, prof in Registries.PROFILES.items():
        assert "vram_mb" in prof, key
        assert "ram_mb" in prof, key


def test_modelspec_wraps_module_and_carries_profile() -> None:
    inner = MLP(in_features=8, out_features=4)
    spec = ModelSpec(inner, vram_mb=100.0, ram_mb=200.0, ram_mb_marginal=150.0)
    assert spec.vram_mb == 100.0
    assert spec.ram_mb == 200.0
    assert spec.ram_mb_marginal == 150.0
    # Forward delegation
    out = spec(torch.zeros(2, 8))
    assert out.shape == (2, 4)


def test_simplecnn_forward_shapes() -> None:
    net = SimpleCNN(in_shape=(3, 32, 32), n_classes=10)
    out = net(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_get_model_unknown_name_raises() -> None:
    with pytest.raises(ValueError):
        Registries.get_model(
            name="not_a_model", n_classes=10, in_shape=(1, 28, 28), dataset="mnist"
        )


def test_get_dataset_unknown_name_raises() -> None:
    with pytest.raises(ValueError):
        Registries.get_dataset("not_a_dataset")
