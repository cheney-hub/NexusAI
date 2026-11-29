"""Capability negotiation for adapters and runtimes (stdlib only).

Backend catalogue strings and model instance attributes used to be unrelated.
This module turns them into a small negotiable contract: callers can require
capabilities before loading an adapter, and failures are typed instead of
appearing as a late ``AttributeError`` during inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Tuple

from .core.errors import CapabilityError

CAPABILITY_VERSION = "nexus-capabilities-v1"


def capability(group: str, name: str) -> str:
    """Build a namespaced capability name such as ``wam.fast_mode``."""

    return f"{group}.{name}"


def _as_tuple(values: Iterable[str] | None) -> Tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(value) for value in values)


def _runtime_capabilities(runtime: Any) -> Tuple[str, ...]:
    """Extract capability strings from a runtime object without importing it."""

    if runtime is None:
        return ()
    values = getattr(runtime, "capabilities", ())
    if hasattr(values, "to_tuple"):
        return tuple(values.to_tuple())
    if hasattr(values, "as_tuple"):
        return tuple(values.as_tuple())
    return _as_tuple(values)


class CapabilitySet:
    """A frozen set of capability strings with explicit requirement checks."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        self._values = frozenset(_as_tuple(values))

    def supports(self, name: str) -> bool:
        return str(name) in self._values

    def require(self, *names: str) -> "CapabilitySet":
        missing = sorted(name for name in names if not self.supports(name))
        if missing:
            raise CapabilityError(
                "missing required capabilities: " + ", ".join(missing),
                details={"missing": missing},
            )
        return self

    def intersect(self, other: Iterable[str] | "CapabilitySet") -> "CapabilitySet":
        values = other.to_tuple() if isinstance(other, CapabilitySet) else _as_tuple(other)
        return CapabilitySet(self._values.intersection(values))

    def union(self, other: Iterable[str] | "CapabilitySet") -> "CapabilitySet":
        values = other.to_tuple() if isinstance(other, CapabilitySet) else _as_tuple(other)
        return CapabilitySet(self._values.union(values))

    def to_tuple(self) -> Tuple[str, ...]:
        return tuple(sorted(self._values))

    def __contains__(self, name: object) -> bool:
        return str(name) in self._values

    def __iter__(self):
        return iter(sorted(self._values))

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"CapabilitySet({list(sorted(self._values))!r})"


@dataclass(frozen=True)
class CapabilityReport:
    """Machine-readable result of a capability negotiation."""

    protocol_version: str
    adapter: Tuple[str, ...] = ()
    backend: Tuple[str, ...] = ()
    runtime: Tuple[str, ...] = ()
    required: Tuple[str, ...] = ()
    satisfied: bool = True
    missing: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "protocol_version": self.protocol_version,
            "adapter": list(self.adapter),
            "backend": list(self.backend),
            "runtime": list(self.runtime),
            "required": list(self.required),
            "satisfied": self.satisfied,
            "missing": list(self.missing),
        }


def capability_report(
    *,
    adapter: Any = None,
    backend: Any = None,
    runtime: Any = None,
    required: Iterable[str] = (),
    backend_name: Optional[str] = None,
) -> CapabilityReport:
    """Combine capability sources and report which required names are missing."""

    adapter_caps = _as_tuple(getattr(adapter, "capabilities", ()))
    if backend is not None and hasattr(backend, "capabilities"):
        backend_caps = _as_tuple(backend.capabilities)
    elif backend is not None:
        backend_caps = _as_tuple(backend)
    elif backend_name is not None:
        from .backends import TARGET_BACKENDS

        spec = TARGET_BACKENDS.get(backend_name)
        backend_caps = spec.capabilities if spec is not None else ()
    else:
        backend_caps = ()

    runtime_caps = _runtime_capabilities(runtime)
    available = CapabilitySet(adapter_caps).union(backend_caps).union(runtime_caps)
    required_tuple = _as_tuple(required)
    missing = tuple(sorted(name for name in required_tuple if not available.supports(name)))
    return CapabilityReport(
        protocol_version=CAPABILITY_VERSION,
        adapter=adapter_caps,
        backend=backend_caps,
        runtime=runtime_caps,
        required=required_tuple,
        satisfied=not missing,
        missing=missing,
    )


def negotiate(
    *,
    adapter: Any = None,
    backend: Any = None,
    runtime: Any = None,
    required: Iterable[str] = (),
    backend_name: Optional[str] = None,
    strict: bool = True,
) -> CapabilityReport:
    """Build a report and optionally raise :class:`CapabilityError`."""

    report = capability_report(
        adapter=adapter,
        backend=backend,
        runtime=runtime,
        required=required,
        backend_name=backend_name,
    )
    if strict and not report.satisfied:
        raise CapabilityError(
            "missing required capabilities: " + ", ".join(report.missing),
            details=report.to_dict(),
        )
    return report


def _mapping_capabilities(value: Mapping[str, Any]) -> Tuple[str, ...]:
    return _as_tuple(value.get("capabilities"))


__all__ = [
    "CAPABILITY_VERSION",
    "CapabilityError",
    "CapabilityReport",
    "CapabilitySet",
    "capability",
    "capability_report",
    "negotiate",
]
