"""Tests for helpers.extensions — the model/dataset registry and plugin loading."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from helpers import extensions
from helpers.extensions import (
    DatasetBundle,
    available_datasets,
    available_models,
    get_dataset_loader,
    get_model_builder,
    register_dataset,
    register_model,
)


@pytest.fixture
def isolated_registry() -> Iterator[None]:
    """Snapshot and restore the global tables so tests cannot leak into each other."""
    models = dict(extensions._MODELS)
    datasets = dict(extensions._DATASETS)
    loaded = extensions._plugins_loaded
    yield
    extensions._MODELS.clear()
    extensions._MODELS.update(models)
    extensions._DATASETS.clear()
    extensions._DATASETS.update(datasets)
    extensions._plugins_loaded = loaded


def test_builtin_models_and_datasets_are_registered() -> None:
    # Importing helpers.registries is what pulls in the built-ins.
    import helpers.registries  # noqa: F401

    assert {"resnet18", "simplecnn", "mlp"} <= set(available_models())
    assert {"cifar10", "mnist", "wikitext"} <= set(available_datasets())


def test_register_and_build_a_model(isolated_registry: None) -> None:
    @register_model("unit_test_net")
    def _build(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        (features,) = in_shape
        return nn.Linear(features, n_classes)

    module = get_model_builder("unit_test_net")(3, (5,))
    assert isinstance(module, nn.Linear)
    assert module.out_features == 3


def test_model_lookup_is_case_insensitive(isolated_registry: None) -> None:
    @register_model("MixedCase")
    def _build(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        return nn.Identity()

    assert get_model_builder("mixedcase") is get_model_builder("MIXEDCASE")


def test_registering_twice_overrides(isolated_registry: None) -> None:
    """Later registration wins — that is what lets a plugin shadow a built-in."""

    @register_model("dup")
    def _first(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        return nn.Linear(1, 1)

    @register_model("dup")
    def _second(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        return nn.Identity()

    assert isinstance(get_model_builder("dup")(1, (1,)), nn.Identity)


def test_unknown_model_error_lists_alternatives() -> None:
    with pytest.raises(ValueError, match="not supported") as exc:
        get_model_builder("no_such_model")
    assert "TESINA_PLUGINS" in str(exc.value)


def test_unknown_dataset_error_lists_alternatives() -> None:
    with pytest.raises(ValueError) as exc:
        get_dataset_loader("no_such_dataset")
    assert "TESINA_PLUGINS" in str(exc.value)


def test_dataset_bundle_unpacks_as_a_plain_tuple(isolated_registry: None) -> None:
    """Call sites predate the NamedTuple and unpack four values positionally."""

    @register_dataset("unit_test_ds")
    def _load(root: Path, download: bool) -> DatasetBundle:
        ds = torch.utils.data.TensorDataset(torch.zeros(2, 4), torch.zeros(2))
        return DatasetBundle(ds, ds, 7, (4,))

    train, test, n_classes, in_shape = get_dataset_loader("unit_test_ds")(
        Path("/tmp"), False
    )
    assert n_classes == 7
    assert in_shape == (4,)
    assert len(train) == len(test) == 2


def test_plugin_module_is_loaded_from_a_file_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    """A model defined entirely outside the repo must become usable."""
    plugin = tmp_path / "outside_plugin.py"
    plugin.write_text(
        "import torch.nn as nn\n"
        "from helpers.extensions import register_model\n"
        "\n"
        "@register_model('from_outside')\n"
        "def _build(n_classes, in_shape):\n"
        "    return nn.Linear(in_shape[0], n_classes)\n"
    )
    monkeypatch.setenv(extensions.PLUGINS_ENV, str(plugin))
    extensions._plugins_loaded = False

    assert "from_outside" in available_models()
    assert get_model_builder("from_outside")(2, (3,)).out_features == 2


def test_missing_plugin_file_raises(
    monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    monkeypatch.setenv(extensions.PLUGINS_ENV, "/definitely/not/here.py")
    extensions._plugins_loaded = False
    with pytest.raises(FileNotFoundError):
        available_models()


def test_empty_plugins_env_is_ignored(
    monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    monkeypatch.setenv(extensions.PLUGINS_ENV, "")
    extensions._plugins_loaded = False
    assert available_models()  # built-ins still there, no exception
