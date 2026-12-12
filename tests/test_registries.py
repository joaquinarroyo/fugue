"""Tests for helpers.registries — JSON loading + ModelSpec construction.

Only models that don't trigger network downloads (mlp, simplecnn, lenet) are
exercised; the rest require torchvision pretrained weights or HuggingFace.
"""

from __future__ import annotations

import pytest
import torch

from fugue.helpers.models import MLP, SimpleCNN
from fugue.helpers.registries import HOST_KEY, ModelSpec, Registries


def test_runs_dict_contains_known_experiments() -> None:
    assert "E01" in Registries.RUNS
    spec = Registries.RUNS["E01"]
    assert "dataset" in spec
    assert "model" in spec
    assert "type" in spec


def test_profiles_loaded() -> None:
    """Whatever is on disk, if anything: the repository ships no profiles
    (``fugue profile`` creates the file), so this checks the shape only."""
    assert isinstance(Registries.PROFILES, dict)
    # Every profile entry must carry vram_mb + ram_mb
    for key, prof in Registries.PROFILES.items():
        assert "vram_mb" in prof, key
        assert "ram_mb" in prof, key


def test_a_missing_profile_file_reads_as_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """No ``ram_profiles.json`` is the state of a fresh checkout: no profiles,
    not an error. The profiler creates it."""
    monkeypatch.setenv("FUGUE_PROFILES_DIR", str(tmp_path / "nowhere"))
    assert Registries._load_json("ram_profiles.json") == {}


def test_profiles_are_nested_by_gpu_key() -> None:
    """``ALL_PROFILES`` must be a 2-level dict keyed by GPU slug, then by
    ``model__dataset`` (plus the bucket's ``_host`` section).
    """
    assert isinstance(Registries.ALL_PROFILES, dict)
    for gpu_key, bucket in Registries.ALL_PROFILES.items():
        assert isinstance(bucket, dict), gpu_key
        for key, prof in bucket.items():
            if key == HOST_KEY:  # machine-level section, not a pair
                continue
            assert "vram_mb" in prof
            assert "ram_mb" in prof


def test_active_profiles_match_gpu_key() -> None:
    """``Registries.PROFILES`` must equal ``ALL_PROFILES[GPU_KEY]`` — i.e. it's
    the active GPU's slice, not the full nested dict.
    """
    bucket = Registries.ALL_PROFILES.get(Registries.GPU_KEY, {})
    assert {k: v for k, v in bucket.items() if k != HOST_KEY} == Registries.PROFILES


def test_no_cuda_borrows_no_card_profiles(monkeypatch) -> None:
    """Without a card there is nothing measured for it, whatever the file holds."""
    from fugue.helpers import hardware

    def _no_cuda(i: int = 0) -> str:
        raise RuntimeError("CUDA not available")

    monkeypatch.setattr(hardware.HardwareInfo, "get_gpu_key", _no_cuda)
    fake_profiles: dict[str, dict[str, dict[str, float]]] = {
        "nvidia-t4": {"resnet18__cifar10": {"vram_mb": 1.0, "ram_mb": 1.0}},
        "nvidia-l4": {"vgg16_cbam__imagenette": {"vram_mb": 1.0, "ram_mb": 1.0}},
    }
    assert Registries._resolve_active_gpu_key(fake_profiles) == "unknown-gpu"


def test_the_profiles_follow_the_selected_gpu(monkeypatch) -> None:
    """``--gpu 1`` on a mixed machine planned with device 0's measurements."""
    from fugue.helpers import hardware

    monkeypatch.setattr(
        hardware.HardwareInfo,
        "get_gpu_key",
        staticmethod(lambda i=0: ["nvidia-t4", "nvidia-l4"][i]),
    )
    Registries.reset_profile_cache()
    try:
        assert Registries.GPU_KEY == "nvidia-t4"
        Registries.use_gpu(1)
        assert Registries.GPU_KEY == "nvidia-l4"
    finally:
        Registries.use_gpu(0)
        Registries.reset_profile_cache()


def test_resolve_active_gpu_key_keeps_an_unprofiled_gpu(monkeypatch, capsys) -> None:
    """An unprofiled GPU keeps its own key — which resolves to no profiles at
    all. It never borrows another card's numbers: that would produce a wrong
    concurrency estimate instead of an absent one.
    """
    from fugue.helpers import hardware

    monkeypatch.setattr(hardware.HardwareInfo, "get_gpu_key", lambda i=0: "nvidia-h100")
    fake_profiles: dict[str, dict[str, dict[str, float]]] = {
        "nvidia-t4": {"x__y": {"vram_mb": 1.0, "ram_mb": 1.0}}
    }
    assert Registries._resolve_active_gpu_key(fake_profiles) == "nvidia-h100"
    assert "nvidia-h100" in capsys.readouterr().out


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


def test_resolve_active_gpu_key_survives_an_empty_profile_file(monkeypatch) -> None:
    """A fresh checkout has not profiled anything yet, and profiles are optional."""
    from fugue.helpers import hardware

    def _no_cuda(i: int = 0) -> str:
        raise RuntimeError("CUDA not available")

    monkeypatch.setattr(hardware.HardwareInfo, "get_gpu_key", _no_cuda)
    assert Registries._resolve_active_gpu_key({}) == "unknown-gpu"
