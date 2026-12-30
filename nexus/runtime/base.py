"""Canonical runtime contract, backends and registry."""
from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol

from ..capabilities import CAPABILITY_VERSION
from ..core.node import Node
from ..registry import Registry

ExecuteNode = Callable[[str, Dict[str, Any], Dict[str, Any]], Any]
_CAPABILITY_FIELDS = ("sequential", "parallel", "distributed", "async_execution", "cancellation", "remote_nodes")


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
        return tuple(sorted(["protocol." + CAPABILITY_VERSION] + ["runtime." + n for n, on in self.__dict__.items() if on]))
    as_tuple = to_tuple


class Runtime(Protocol):
    """Duck-typed runtime surface used by ``Graph.run``."""
    name: str
    capabilities: RuntimeCapabilities

    def execute(self, node: Any, inputs: Mapping[str, Any], ctx: dict) -> Any: ...
    def execute_graph(self, graph: Any, inputs: Mapping[str, Any], ctx: Optional[dict], execute_node: Any) -> dict: ...


def capabilities_of(runtime: Any) -> RuntimeCapabilities:
    value = getattr(runtime, "capabilities", None)
    if isinstance(value, RuntimeCapabilities): return value
    if value is None: return RuntimeCapabilities(parallel=bool(getattr(runtime, "execute_graph", None)))
    flags = {name: bool(getattr(value, name, False)) for name in _CAPABILITY_FIELDS}; flags["sequential"] = True
    return RuntimeCapabilities(**flags)


class LocalRuntime:
    """Execute nodes synchronously in the current process."""
    name = "local"
    capabilities = RuntimeCapabilities(sequential=True)

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any: return node.step(inputs, ctx)


class ClusterRuntime:
    """Execute nodes level-by-level, with each level running in parallel."""
    name = "cluster"
    capabilities = RuntimeCapabilities(sequential=True, parallel=True)

    def __init__(self, workers: Optional[int] = None, *, mode: str = "thread") -> None:
        if workers is not None and int(workers) < 1:
            raise ValueError("workers must be at least 1")
        self.workers = int(workers) if workers is not None else max(1, os.cpu_count() or 1)
        self.mode = mode; self._delegate: Optional[Any] = None
        if mode == "thread": return
        factory = runtimes.get(mode)
        if factory is None:
            available = ", ".join(runtimes.list())
            raise ValueError("unknown runtime mode %r; available: thread%s" % (mode, (", " + available) if available else ""))
        self._delegate = factory(workers=self.workers)
        self.name = getattr(self._delegate, "name", mode)
        self.capabilities = getattr(self._delegate, "capabilities", RuntimeCapabilities(distributed=True, remote_nodes=True))

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        if self._delegate is not None and hasattr(self._delegate, "execute"): return self._delegate.execute(node, inputs, ctx)
        return node.step(inputs, ctx)

    def execute_graph(self, graph: Any, inputs: Mapping[str, Any], ctx: Optional[Dict[str, Any]], execute_node: Optional[ExecuteNode] = None) -> Dict[str, Any]:
        if self._delegate is not None and hasattr(self._delegate, "execute_graph"):
            return self._delegate.execute_graph(graph, inputs, ctx, execute_node)
        outputs: Dict[str, Any] = dict(inputs)
        shared: Dict[str, Any] = {} if ctx is None else ctx
        run_node: ExecuteNode = execute_node or (lambda name, node_inputs, context: self.execute(graph.nodes[name], node_inputs, context))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for level in graph.levels():
                node_inputs = {name: graph.node_inputs(name, outputs) for name in level}
                futures = {name: pool.submit(run_node, name, node_inputs[name], shared) for name in level}
                try:
                    for name, future in futures.items(): outputs[name] = future.result()
                except Exception:
                    for future in futures.values(): future.cancel()
                    wait(list(futures.values()), timeout=1)
                    raise
        return {name: outputs[name] for name in graph.order()}


class RuntimeRegistry(Registry[Any]):
    """Name -> runtime factory registry built on the generic :class:`Registry`."""
    def __init__(self) -> None:
        super().__init__(label="runtime", entry_point_group="nexus.runtime")

    def register(self, name: str, factory: Optional[Callable[..., Any]] = None, *, capabilities: Optional[RuntimeCapabilities] = None) -> Any:
        declared = capabilities or RuntimeCapabilities(sequential=True, parallel=True, distributed=True, remote_nodes=True)
        return super().register(name, factory, capabilities=declared)

    def capabilities(self, name: str) -> Optional[RuntimeCapabilities]: return self.metadata(name).get("capabilities")
    def describe(self) -> List[Dict[str, Any]]: return [{"name": name, "capabilities": self.capabilities(name).to_tuple()} for name in self.list()]


runtimes = RuntimeRegistry()


def describe(runtime: Any) -> Dict[str, Any]:
    return {"name": getattr(runtime, "name", type(runtime).__name__), "capabilities": capabilities_of(runtime).to_tuple()}


describe_runtime = describe

__all__ = ["ClusterRuntime", "ExecuteNode", "LocalRuntime", "Runtime", "RuntimeCapabilities", "RuntimeRegistry", "capabilities_of", "describe", "describe_runtime", "runtimes"]
