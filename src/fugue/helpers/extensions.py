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

    FUGUE_PLUGINS=my_lab.models,/abs/path/to/extra_models.py

Installed packages can register themselves instead by declaring a
``fugue.plugins`` entry point; its value is imported at the same moment.
Either way the plugin module only needs ``helpers.extensions`` — it never
imports the core.

A registered model still needs a RAM/VRAM profile before it can run under the
concurrency estimator; ``fugue profile --filter
<model>__<dataset>`` produces one.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import torch.nn as nn

PLUGINS_ENV = "FUGUE_PLUGINS"
ENTRY_POINT_GROUP = "fugue.plugins"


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
# Quoted so importing this module costs no torch: every registry calls
# load_plugins(), and `fugue list` and `figs` must not pay for the
# training stack just to find out what is registered.
type ModelBuilder = Callable[[int, tuple[int, ...]], nn.Module]
# A dataset factory takes a storage root and whether it may hit the network.
DatasetLoader = Callable[[Path, bool], DatasetBundle]

_MODELS: dict[str, ModelBuilder] = {}
_DATASETS: dict[str, DatasetLoader] = {}
_plugins_loaded = False

#: Plugin files already executed, by resolved path.
_loaded_files: set[Path] = set()

#: Namespace for plugin modules loaded from a file, so a plugin named after a
#: real package does not shadow it.
_PLUGIN_MODULE_PREFIX = "fugue_plugin_"
_plugins_loading = False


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
        if path in _loaded_files:
            # This file, already loaded — by an earlier call, or because
            # something resolved one of its classes by import path. Executing
            # it again would build a second module object and re-run every
            # registration in it, and the registries reject a slug that is
            # taken: an executor registered by a plugin made the plugin
            # unloadable on the next command.
            #
            # Keyed on the resolved path, not the basename: two plugins may
            # both be called plugin.py, and one called csv.py must not be
            # mistaken for the standard library module of that name.
            return
        name = f"{_PLUGIN_MODULE_PREFIX}{path.stem}"
        mod_spec = importlib.util.spec_from_file_location(name, path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load plugin from {path}")
        module = importlib.util.module_from_spec(mod_spec)
        # Under a namespaced name, and also under its own, so that a
        # registration target naming the plugin's own class resolves to this
        # module. The namespaced entry is what keeps a plugin called
        # `pandas.py` from shadowing the real package for the whole process.
        sys.modules[name] = module
        claimed_stem = path.stem not in sys.modules
        if claimed_stem:
            sys.modules[path.stem] = module
        try:
            mod_spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            if claimed_stem:
                del sys.modules[path.stem]
            # Remembered as attempted: re-executing it would hit
            # "already registered" from whatever it managed to register before
            # failing, and mask the real error with that one.
            _loaded_files.add(path)
            raise
        _loaded_files.add(path)
    else:
        importlib.import_module(spec)


def load_plugins(force: bool = False) -> None:
    """Import every external plugin, once per process.

    Sources, in order: the ``FUGUE_PLUGINS`` environment variable (comma
    separated module paths or ``.py`` files), then any installed distribution
    declaring a ``fugue.plugins`` entry point.  Later registrations win, so a
    plugin can deliberately shadow a built-in name.
    """
    global _plugins_loaded, _plugins_loading
    if (_plugins_loaded and not force) or _plugins_loading:
        # ``_plugins_loading`` guards re-entry: a plugin that looks up a model
        # while being imported would otherwise recurse. It is deliberately NOT
        # the same flag as ``_plugins_loaded`` — marking the load complete
        # before it runs would memoise a *failed* import as a success, and the
        # missing model would resurface much later as "Model not supported".
        return
    _plugins_loading = True
    try:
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
    finally:
        _plugins_loading = False
    _plugins_loaded = True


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
