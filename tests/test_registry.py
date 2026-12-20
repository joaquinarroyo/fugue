"""Tests for helpers.registry — the generic Registry, the model and dataset
registries built on it, and plugin loading."""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from fugue.helpers import registry
from fugue.helpers.registries import (
    DATASETS,
    MODELS,
    DatasetBundle,
    Registries,
    register_dataset,
    register_model,
)
from fugue.helpers.registry import Registry

available_models = Registries.available_models
available_datasets = Registries.available_datasets
get_model_builder = MODELS.get
get_dataset_loader = DATASETS.get


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Snapshot and restore the global tables so tests cannot leak into each other."""
    monkeypatch.setattr(MODELS, "_entries", dict(MODELS._entries))
    monkeypatch.setattr(DATASETS, "_entries", dict(DATASETS._entries))
    loaded = registry._plugins_loaded
    yield
    registry._plugins_loaded = loaded
    registry._plugins_loading = False


# ── Registry[T] ──────────────────────────────────────────────────────────────


def test_a_registry_resolves_import_paths_on_first_use() -> None:
    reg: Registry[object] = Registry("thing")
    reg.register("Path", "pathlib:Path")
    assert reg.names() == ["path"]
    assert reg.get("PATH") is Path
    assert reg._entries["path"] is Path  # memoised


def test_a_registry_refuses_a_name_twice() -> None:
    reg: Registry[int] = Registry("thing")
    reg.register("a", 1)
    with pytest.raises(ValueError, match="thing 'A' is already registered"):
        reg.register("A", 2)


def test_a_registry_filters_on_declared_attributes() -> None:
    class Flag:
        def __init__(self, on: bool) -> None:
            self.on = on

    reg: Registry[Flag] = Registry("flag")
    on, off = Flag(True), Flag(False)
    reg.register("on", on)
    reg.register("off", off)
    assert reg.where(on=True) == [on]
    assert "ON" in reg and "nope" not in reg


def test_an_unknown_name_lists_what_exists_and_how_to_add_one() -> None:
    reg: Registry[int] = Registry("thing", hint="Register one with @thing")
    reg.register("a", 1)
    with pytest.raises(ValueError, match=r"unknown thing 'b'. Registered: a. Reg"):
        reg.get("b")


def test_case_sensitive_names_can_opt_out_of_lower_casing() -> None:
    reg: Registry[int] = Registry("id", normalize=str)
    reg.register("exp01", 1)
    assert "exp01" in reg and "e01" not in reg


# ── Models and datasets ──────────────────────────────────────────────────────


def test_builtin_models_and_datasets_are_registered() -> None:
    assert {"resnet18", "simplecnn", "mlp"} <= set(available_models())
    assert set(available_models()) == {"mlp", "simplecnn", "resnet18", "resnet50"}
    assert {"cifar10", "cifar100", "mnist"} <= set(available_datasets())


def test_the_core_ships_only_the_standard_set() -> None:
    """The thesis's own models and datasets register from its plugin; a plain
    install has the standard ones and nothing named after one study."""
    from fugue.helpers.registries import DATASETS, MODELS

    assert MODELS.names() == ["mlp", "simplecnn", "resnet18", "resnet50"]
    assert DATASETS.names()[:3] == ["mnist", "cifar10", "cifar100"]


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


def test_a_built_in_model_cannot_be_shadowed(isolated_registry: None) -> None:
    """The name is a data key in the results: a plugin that replaced
    ``resnet18`` would leave two models recorded under one name."""
    with pytest.raises(ValueError, match="already registered"):

        @register_model("resnet18")
        def _other(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
            return nn.Identity()


def test_unknown_model_error_lists_alternatives() -> None:
    with pytest.raises(ValueError, match="unknown model") as exc:
        get_model_builder("no_such_model")
    assert "FUGUE_PLUGINS" in str(exc.value)


def test_unknown_dataset_error_lists_alternatives() -> None:
    with pytest.raises(ValueError) as exc:
        get_dataset_loader("no_such_dataset")
    assert "FUGUE_PLUGINS" in str(exc.value)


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
        "from fugue.helpers.registries import register_model\n"
        "\n"
        "@register_model('from_outside')\n"
        "def _build(n_classes, in_shape):\n"
        "    return nn.Linear(in_shape[0], n_classes)\n"
    )
    monkeypatch.setenv(registry.PLUGINS_ENV, str(plugin))
    registry._plugins_loaded = False

    assert "from_outside" in available_models()
    assert get_model_builder("from_outside")(2, (3,)).out_features == 2


def test_missing_plugin_file_raises(
    monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    monkeypatch.setenv(registry.PLUGINS_ENV, "/definitely/not/here.py")
    registry._plugins_loaded = False
    with pytest.raises(FileNotFoundError):
        available_models()


def test_a_failed_plugin_load_is_not_memoised_as_success(
    monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    """A broken plugin must keep raising, not vanish into a "loaded" flag.

    Marking the load complete before running it turned the second call into a
    clean return with the plugin's models silently absent — surfacing much
    later as an unrelated-looking "unknown model".
    """
    monkeypatch.setenv(registry.PLUGINS_ENV, "/definitely/not/here.py")
    registry._plugins_loaded = False

    with pytest.raises(FileNotFoundError):
        available_models()
    with pytest.raises(FileNotFoundError):
        available_models()  # still raises; the failure was not cached

    assert registry._plugins_loaded is False
    assert registry._plugins_loading is False  # guard released


def test_empty_plugins_env_is_ignored(
    monkeypatch: pytest.MonkeyPatch, isolated_registry: None
) -> None:
    monkeypatch.setenv(registry.PLUGINS_ENV, "")
    registry._plugins_loaded = False
    assert available_models()  # built-ins still there, no exception


def test_a_plugin_file_is_imported_once_even_if_something_imports_it_by_name(
    tmp_path, monkeypatch
) -> None:
    """A plugin that registers an executor names its own class as an import
    target. Resolving that target imported the file a second time, under a
    second module object, and every registration ran again — the registries
    reject a slug that is taken, so the plugin became unloadable on the next
    command. Found by installing the package and writing one.
    """
    import sys

    plugin = tmp_path / "counted_plugin.py"
    plugin.write_text(
        "\n".join(
            [
                "import os",
                "os.environ['FUGUE_PLUGIN_LOADS'] = str(",
                "    int(os.environ.get('FUGUE_PLUGIN_LOADS', '0')) + 1)",
            ]
        )
    )
    monkeypatch.setenv("FUGUE_PLUGIN_LOADS", "0")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(registry.PLUGINS_ENV, str(plugin))
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    sys.modules.pop("counted_plugin", None)

    try:
        registry.load_plugins(force=True)
        # What resolving an import target does, and what used to load the
        # file a second time.
        importlib.import_module("counted_plugin")

        registry.load_plugins(force=True)
        assert os.environ["FUGUE_PLUGIN_LOADS"] == "1"
    finally:
        sys.modules.pop("counted_plugin", None)
        registry._plugins_loaded = False


def test_a_relative_plugin_path_is_made_absolute_for_child_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ray Tune trial runs in a directory of its own and loads the plugins
    again from the inherited variable: a relative path named nothing there."""
    plugin = tmp_path / "rel_plugin.py"
    plugin.write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(registry.PLUGINS_ENV, "rel_plugin.py, some.module")
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "_loaded_files", set())
    monkeypatch.setattr(registry.importlib, "import_module", lambda name: None)
    registry.load_plugins()
    assert os.environ[registry.PLUGINS_ENV] == f"{plugin.resolve()},some.module"
