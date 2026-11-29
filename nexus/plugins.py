"""Dependency-free discovery of pip-installable NexusAI extensions.

Backends and WAM components can be shipped as separate packages and found via
``importlib.metadata`` entry points. Discovery is best-effort: a broken plugin
is reported through :func:`discover` instead of breaking import of NexusAI.
"""

from __future__ import annotations

from importlib import metadata
from typing import Any, Callable, Dict, Iterable, List, Tuple


def iter_entry_points(group: str) -> List[Any]:
    """Return entry points for ``group`` across Python 3.9-3.13."""
    try:
        entry_points = metadata.entry_points()
    except Exception:  # pragma: no cover - defensive for exotic environments
        return []
    if hasattr(entry_points, "select"):  # Python 3.10+
        return list(entry_points.select(group=group))
    return list(entry_points.get(group, []))  # Python 3.9


def discover(group: str) -> Tuple[Dict[str, Any], List[str]]:
    """Load plugins and return ``(factories, errors)``.

    Each entry point must resolve to a callable factory. Duplicate names are
    ignored so a locally registered factory always wins.
    """

    factories: Dict[str, Any] = {}
    errors: List[str] = []
    for entry_point in iter_entry_points(group):
        try:
            factory = entry_point.load()
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            errors.append(f"{entry_point.name}: {exc}")
            continue
        if not callable(factory):
            errors.append(f"{entry_point.name}: entry point is not callable")
            continue
        factories.setdefault(entry_point.name, factory)
    return factories, errors


def register_all(
    registrar: Callable[..., Any], group: str
) -> Tuple[List[str], List[str]]:
    """Register every discovered plugin through ``registrar(name, factory)``."""

    factories, errors = discover(group)
    registered: List[str] = []
    for name, factory in factories.items():
        try:
            registrar(name, factory)
            registered.append(name)
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            errors.append(f"{name}: {exc}")
    return registered, errors


__all__ = ["discover", "iter_entry_points", "register_all"]
