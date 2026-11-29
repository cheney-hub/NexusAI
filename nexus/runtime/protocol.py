"""Runtime capability contract for local and injected execution backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol

# Keep this literal in sync with nexus.capabilities.CAPABILITY_VERSION. It is
# duplicated to avoid a package-level circular import during initialisation.
CAPABILITY_VERSION = "nexus-capabilities-v1"


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Declarative capabilities of a graph/runtime backend."""

    sequential: bool = True
    parallel: bool = False
    distributed: bool = False
    async_execution: bool = False
    cancellation: bool = False
    remote_nodes: bool = False

    def to_tuple(self) -> tuple:
        names = []
        for field, enabled in self.__dict__.items():
            if enabled:
                names.append(f"runtime.{field}")
        names.append(f"protocol.{CAPABILITY_VERSION}")
        return tuple(sorted(names))

    as_tuple = to_tuple


class Runtime(Protocol):
    """Duck-typed runtime surface used by :meth:`Graph.run`.

    Existing runtimes only need ``execute(node, inputs, ctx)``. Advanced
    backends may add ``execute_graph``, ``execute_graph_async``, ``health``,
    ``cancel`` and ``close``.
    """

    name: str
    capabilities: RuntimeCapabilities

    def execute(self, node: Any, inputs: Mapping[str, Any], ctx: dict) -> Any:
        ...

    def execute_graph(self, graph: Any, inputs: Mapping[str, Any], ctx: Optional[dict], execute_node: Any) -> dict:
        ...


def capabilities_of(runtime: Any) -> RuntimeCapabilities:
    """Return declared capabilities or a conservative local default."""

    value = getattr(runtime, "capabilities", None)
    if isinstance(value, RuntimeCapabilities):
        return value
    if value is not None:
        return RuntimeCapabilities(
            sequential=True,
            parallel=bool(getattr(value, "parallel", False)),
            distributed=bool(getattr(value, "distributed", False)),
            async_execution=bool(getattr(value, "async_execution", False)),
            cancellation=bool(getattr(value, "cancellation", False)),
            remote_nodes=bool(getattr(value, "remote_nodes", False)),
        )
    return RuntimeCapabilities(sequential=True, parallel=bool(getattr(runtime, "execute_graph", None)))


__all__ = ["Runtime", "RuntimeCapabilities", "capabilities_of"]
