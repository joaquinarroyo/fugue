"""One registry for every "name → thing" table, and the plugins that fill them.

Strategies, workloads, tasks, optimizers, split kinds, models and datasets are
all the same shape: a name somebody types (``--exec mp``, ``"type": "cv"``,
``"model": "resnet18"``) and the object it stands for. Each used to be a dict
with its own rules — one lower-cased, one did not; one let a plugin replace a
built-in, the others refused; two listed built-ins by import path, the rest
imported them — so learning to register one taught nothing about the next.

:class:`Registry` is that dict, written once:

* **Names are normalised** (lower-cased by default) on the way in and on the
  way out, so ``"AdamW"`` and ``"adamw"`` reach the same entry.
* **A name is registered once.** A second registration raises, built-in or
  not: a plugin that silently replaced ``resnet18`` would leave every row that
  says ``resnet18`` meaning two different models.
* **An entry may be an import path** (``"module:attr"``), resolved on first
  use. Reading which names exist must not import torch: that is what keeps
  ``fugue --help`` and ``fugue list`` cheap (``tests/test_torch_free_paths.py``).
* **Lookups load the plugins first**, once per process, so a name a plugin
  registers is there whoever asks first.

Plugins come from ``$FUGUE_PLUGINS`` (comma-separated module paths or ``.py``
files) and from installed distributions declaring a ``fugue.plugins`` entry
point. A plugin module only needs the ``register_*`` functions — it never
imports the core.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from pkgutil import resolve_name
from typing import Any

PLUGINS_ENV = "FUGUE_PLUGINS"
ENTRY_POINT_GROUP = "fugue.plugins"


def resolve[T](target: str | T) -> T | Any:
    """The object itself, or the one its ``"module:attr"`` path names."""
    if isinstance(target, str):
        return resolve_name(target)
    return target


class Registry[T]:
    """A table of names, each standing for one object or its import path.

    Args:
        kind: What an entry is, for messages: ``"unknown {kind} 'x'"``.
        normalize: How a name is keyed. Lower-cased unless the names are
            data keys that are case-sensitive.
        hint: Appended to the "unknown" error, to say how to add one.
    """

    def __init__(
        self,
        kind: str,
        *,
        normalize: Callable[[str], str] = str.lower,
        hint: str = "",
    ) -> None:
        self.kind = kind
        self.hint = hint
        self._normalize = normalize
        self._entries: dict[str, T | str] = {}

    def key(self, name: str) -> str:
        """The form ``name`` is stored under."""
        return self._normalize(name.strip())

    # ── Writing ──────────────────────────────────────────────────────────

    def register(self, name: str, target: T | str) -> T | str:
        """Add ``target`` (the object, or its ``"module:attr"``) under ``name``.

        Raises if the name is taken: there is no way to replace an entry by
        registering over it.
        """
        key = self.key(name)
        if key in self._entries:
            raise ValueError(f"{self.kind} {name!r} is already registered")
        self._entries[key] = target
        return target

    def decorator(self, name: str) -> Callable[[T], T]:
        """``@registry.decorator("name")``: register what it decorates."""

        def wrap(obj: T) -> T:
            self.register(name, obj)
            return obj

        return wrap

    def unregister(self, name: str) -> None:
        """Remove an entry, if there is one. For tests and plugin reloads."""
        self._entries.pop(self.key(name), None)

    # ── Reading ──────────────────────────────────────────────────────────

    def get(self, name: str) -> T:
        """The object registered under ``name``, importing it on first use."""
        load_plugins()
        key = self.key(name) if isinstance(name, str) else name
        if key not in self._entries:
            known = ", ".join(self._entries)
            message = f"unknown {self.kind} {name!r}. Registered: {known}"
            raise ValueError(message + (f". {self.hint}" if self.hint else ""))
        entry = self._entries[key]
        if isinstance(entry, str):
            entry = resolve(entry)
            # Memoised: a run asks for the same entry once per job.
            self._entries[key] = entry
        return entry  # type: ignore[return-value]

    def why_not_callable(self, name: str, *params: str) -> str | None:
        """Why the entry cannot be called with ``params``, or None if it can.

        Imports the entry and reads its signature; calls nothing. An entry
        given by import path is not looked at until something asks for it, so
        a typo in the path, a module that does not import or a factory with
        another signature would otherwise wait for the first job.
        """
        path = self._entries.get(self.key(name))
        origin = f" ({path})" if isinstance(path, str) else ""
        try:
            entry = self.get(name)
        except Exception as exc:
            return f"does not import{origin}: {type(exc).__name__}: {exc}"
        if not callable(entry):
            return f"is not callable{origin}: {entry!r}"
        try:
            signature = inspect.signature(entry)
        except (TypeError, ValueError):
            return None  # written in C, with no signature to read
        try:
            signature.bind(*params)
        except TypeError as exc:
            wanted = ", ".join(params)
            return f"must accept ({wanted}), not {signature}{origin}: {exc}"
        return None

    def names(self) -> list[str]:
        """Every registered name, in registration order. Imports nothing."""
        load_plugins()
        return list(self._entries)

    def __contains__(self, name: object) -> bool:
        load_plugins()
        return isinstance(name, str) and self.key(name) in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self.names())

    def items(self) -> list[tuple[str, T]]:
        """``(name, object)`` pairs, in registration order, imports resolved."""
        return [(name, self.get(name)) for name in self.names()]

    def values(self) -> list[T]:
        return [obj for _, obj in self.items()]

    def where(self, **attrs: Any) -> list[T]:
        """The entries whose attributes equal every ``attrs`` value.

        ``STRATEGIES.where(parallel=True)``: what a caller filters on is
        declared on the entry, never a list of names kept somewhere else.
        """
        return [
            obj
            for obj in self.values()
            if all(getattr(obj, attr, None) == value for attr, value in attrs.items())
        ]

    def union(self, attr: str) -> list[str]:
        """Every item of each entry's ``attr`` tuple, deduplicated in
        registration order: the columns the registered entries record."""
        return ordered_union(getattr(obj, attr, ()) for obj in self.values())

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {list(self._entries)})"


def ordered_union(groups: Iterable[Iterable[str]]) -> list[str]:
    """The items of ``groups`` in first-seen order, each once."""
    return list(dict.fromkeys(item for group in groups for item in group))


# ── Plugins ──────────────────────────────────────────────────────────────────

_plugins_loaded = False
_plugins_loading = False

#: Plugin files already executed, by resolved path.
_loaded_files: set[Path] = set()

#: Namespace for plugin modules loaded from a file, so a plugin named after a
#: real package does not shadow it.
_PLUGIN_MODULE_PREFIX = "fugue_plugin_"


def _is_file_spec(spec: str) -> bool:
    return spec.endswith(".py") or os.sep in spec


def _absolutize_plugins_env() -> None:
    """Rewrite ``$FUGUE_PLUGINS`` with every file path made absolute.

    Every process that trains inherits the variable and loads the plugins
    again — MPS clients, Ray actors, Tune trials. A Tune trial runs in a
    directory of its own, so a relative path that resolved in the shell that
    launched the run named nothing there, and the trial died on "plugin file
    not found". Resolved once, here, against the directory the run was
    launched from, before any child is started.
    """
    raw = os.environ.get(PLUGINS_ENV, "")
    if not raw:
        return
    specs = [s.strip() for s in raw.split(",")]
    fixed = [
        str(Path(s).expanduser().resolve()) if s and _is_file_spec(s) else s
        for s in specs
    ]
    if fixed != specs:
        os.environ[PLUGINS_ENV] = ",".join(fixed)


def _import_plugin(spec: str) -> None:
    """Import one plugin, given either a module path or a filesystem path."""
    spec = spec.strip()
    if not spec:
        return
    if _is_file_spec(spec):
        path = Path(spec).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Plugin file not found: {path}")
        if path in _loaded_files:
            # This file, already loaded — by an earlier call, or because
            # something resolved one of its classes by import path. Executing
            # it again would build a second module object and re-run every
            # registration in it, and the registries reject a name that is
            # taken: the plugin would become unloadable on the next command.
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
    declaring a ``fugue.plugins`` entry point. A plugin that registers a name
    already taken fails to load: built-ins cannot be shadowed.
    """
    global _plugins_loaded, _plugins_loading
    if (_plugins_loaded and not force) or _plugins_loading:
        # ``_plugins_loading`` guards re-entry: a plugin that looks something
        # up while being imported would otherwise recurse. It is deliberately
        # NOT the same flag as ``_plugins_loaded`` — marking the load complete
        # before it runs would memoise a *failed* import as a success, and the
        # missing entry would resurface much later as "unknown model".
        return
    _plugins_loading = True
    try:
        _absolutize_plugins_env()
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
