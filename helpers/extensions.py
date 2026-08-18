"""Extension points for models and datasets.

WHY THIS EXISTS.  Adding a model used to mean editing a ``match`` arm inside an
827-line module, and adding a dataset meant editing a second one — so anything
new had to live in this repository and be merged into its core.  Both are now
name -> factory tables that anything can write to, including code that lives
outside the checkout entirely.

Registering from inside the repo::

    @register_model("resnet18")
    def _build(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
        ...

Registering from outside it — write a module that calls the same decorators and
point the framework at it::

    TESINA_PLUGINS=my_lab.models,/abs/path/to/extra_models.py

Installed packages can register themselves instead by declaring a
``tesina.plugins`` entry point; its value is imported at the same moment.
Either way the plugin module only needs ``helpers.extensions`` — it never
imports the core.

A registered model still needs a RAM/VRAM profile before it can run under the
concurrency estimator; ``python -m registry.profile_resources --filter
<model>__<dataset>`` produces one.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import torch.nn as nn

PLUGINS_ENV = "TESINA_PLUGINS"
ENTRY_POINT_GROUP = "tesina.plugins"


class DatasetBundle(NamedTuple):
    """What a dataset loader returns.

    A ``NamedTuple`` so the historical ``train, test, n_classes, in_shape =
    get_dataset(...)`` unpacking at every call site keeps working unchanged,
    while new code can use the field names.

    Fields:
        train: Training split (a ``torch.utils.data.Dataset``)
        test: Evaluation split
        n_classes: Number of classes — repurposed as vocabulary size for
            language-modeling datasets
        in_shape: Per-sample input shape, without the batch dimension
    """

    train: Any
    test: Any
    n_classes: int
    in_shape: tuple[int, ...]


# A model factory takes the dataset-derived shape info and returns a bare module.
ModelBuilder = Callable[[int, tuple[int, ...]], nn.Module]
# A dataset factory takes a storage root and whether it may hit the network.
DatasetLoader = Callable[[Path, bool], DatasetBundle]

_MODELS: dict[str, ModelBuilder] = {}
_DATASETS: dict[str, DatasetLoader] = {}
_plugins_loaded = False


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Register a model factory under ``name`` (case-insensitive).

    The factory receives ``(n_classes, in_shape)`` and returns an
    ``nn.Module``. Re-registering a name replaces it, which is what lets a
    plugin override a built-in.
    """

    def decorate(fn: ModelBuilder) -> ModelBuilder:
        _MODELS[name.lower()] = fn
        return fn

    return decorate


def register_dataset(name: str) -> Callable[[DatasetLoader], DatasetLoader]:
    """Register a dataset factory under ``name`` (case-insensitive).

    The factory receives ``(root, download)`` and returns a
    :class:`DatasetBundle`. When ``download`` is False the loader must not hit
    the network, and must raise naming the path it expected to find.
    """

    def decorate(fn: DatasetLoader) -> DatasetLoader:
        _DATASETS[name.lower()] = fn
        return fn

    return decorate


def _import_plugin(spec: str) -> None:
    """Import one plugin, given either a module path or a filesystem path."""
    spec = spec.strip()
    if not spec:
        return
    if spec.endswith(".py") or os.sep in spec:
        path = Path(spec).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Plugin file not found: {path}")
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load plugin from {path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        importlib.import_module(spec)


def load_plugins(force: bool = False) -> None:
    """Import every external plugin, once per process.

    Sources, in order: the ``TESINA_PLUGINS`` environment variable (comma
    separated module paths or ``.py`` files), then any installed distribution
    declaring a ``tesina.plugins`` entry point.  Later registrations win, so a
    plugin can deliberately shadow a built-in name.
    """
    global _plugins_loaded
    if _plugins_loaded and not force:
        return
    # Set before importing: a plugin that itself looks up a model would
    # otherwise recurse back into this function.
    _plugins_loaded = True

    for spec in os.environ.get(PLUGINS_ENV, "").split(","):
        _import_plugin(spec)

    try:
        from importlib.metadata import entry_points

        for ep in entry_points(group=ENTRY_POINT_GROUP):
            ep.load()
    except Exception as exc:  # pragma: no cover - depends on installed dists
        raise ImportError(
            f"Failed loading {ENTRY_POINT_GROUP} entry points: {exc}"
        ) from exc


def available_models() -> list[str]:
    """Every registered model name, built-ins and plugins alike."""
    load_plugins()
    return sorted(_MODELS)


def available_datasets() -> list[str]:
    """Every registered dataset name, built-ins and plugins alike."""
    load_plugins()
    return sorted(_DATASETS)


def get_model_builder(name: str) -> ModelBuilder:
    """Look up a model factory, or raise listing what is registered."""
    load_plugins()
    try:
        return _MODELS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Model not supported: {name!r}. Registered: {sorted(_MODELS)}. "
            f"Register your own with @register_model and point "
            f"${PLUGINS_ENV} at the module that defines it."
        ) from None


def get_dataset_loader(name: str) -> DatasetLoader:
    """Look up a dataset factory, or raise listing what is registered."""
    load_plugins()
    try:
        return _DATASETS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Dataset not supported: {name!r}. Registered: {sorted(_DATASETS)}. "
            f"Register your own with @register_dataset and point "
            f"${PLUGINS_ENV} at the module that defines it."
        ) from None
