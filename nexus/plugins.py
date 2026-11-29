"""Dependency-free discovery of pip-installable NexusAI extensions."""
from __future__ import annotations
from importlib import metadata
from typing import Any, Callable, Dict, Iterable, List, Tuple


def iter_entry_points(group: str) -> List[Any]:
    try:
        entry_points = metadata.entry_points()
    except Exception:  # pragma: no cover - defensive for exotic environments
        return []
    if hasattr(entry_points, "select"):
        return list(entry_points.select(group=group))
    return list(entry_points.get(group, []))  # Python 3.9


def discover(group: str) -> Tuple[Dict[str, Any], List[str]]:
    factories: Dict[str, Any] = {}
    errors: List[str] = []
    for entry_point in iter_entry_points(group):
        try:
            factory = entry_point.load()
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            errors.append("%s: %s" % (entry_point.name, exc))
            continue
        if not callable(factory):
            errors.append("%s: entry point is not callable" % entry_point.name)
            continue
        factories.setdefault(entry_point.name, factory)
    return factories, errors


def register_all(registrar: Callable[..., Any], group: str) -> Tuple[List[str], List[str]]:
    factories, errors = discover(group)
    registered: List[str] = []
    for name, factory in factories.items():
        try:
            registrar(name, factory)
            registered.append(name)
        except Exception as exc:  # pragma: no cover - depends on installed plugins
            errors.append("%s: %s" % (name, exc))
    return registered, errors


__all__ = ["discover", "iter_entry_points", "register_all"]
