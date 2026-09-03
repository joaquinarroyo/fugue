"""One way to declare "the thing that does this", across every registry.

A spec names what it will need later: an executor class, a feature builder, the
function that draws a comparison. Three registries had three different rules for
how that name is written — ``ExecutorSpec`` took the class *or* an import path,
``FeatureSet`` and ``Comparison`` took only a path, and ``TaskSpec`` and
``OptimizerSpec`` took only the callable. So an author registering two of them
learned two conventions, and the path-only ones forced a plugin to spell out the
module name its own file happened to be loaded under.

The union is what every one of them accepts now: pass the object when you have
it, pass ``"module:attr"`` when importing it early would cost something — which
is the whole reason the strings exist, since reading a registry must not drag in
torch or matplotlib.
"""

from __future__ import annotations

from pkgutil import resolve_name
from typing import Any


def resolve[T](target: str | T) -> T | Any:
    """The object itself, or the one its ``"module:attr"`` path names."""
    if isinstance(target, str):
        return resolve_name(target)
    return target
