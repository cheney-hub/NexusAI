"""Threaded parallel execution backend with external-runtime delegation.

``ClusterRuntime`` runs independent graph levels concurrently with a
``ThreadPoolExecutor``. This is deliberately process-free: nodes, observations
and model adapters do not need to be picklable, which matters for VLA clients.
Non-thread modes are resolved through :mod:`nexus.runtime.registry`, so a
distributed backend can be injected without changing ``Graph.run``.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, Mapping, Optional

from ..core.node import Node
from .protocol import RuntimeCapabilities
from .registry import runtimes

ExecuteNode = Callable[[str, Dict[str, Any], Dict[str, Any]], Any]


class ClusterRuntime:
    """Execute nodes level-by-level, with each level running in parallel."""

    name = "cluster"
    capabilities = RuntimeCapabilities(sequential=True, parallel=True)

    def __init__(self, workers: Optional[int] = None, *, mode: str = "thread") -> None:
        self.workers = workers or max(1, os.cpu_count() or 1)
        self.mode = mode
        self._delegate: Optional[Any] = None
        if mode != "thread":
            factory = runtimes.get(mode)
            if factory is None:
                available = ", ".join(runtimes.list())
                raise ValueError(
                    f"unknown runtime mode {mode!r}; available: thread"
                    + (f", {available}" if available else "")
                )
            self._delegate = factory(workers=self.workers)
            self.name = getattr(self._delegate, "name", mode)
            self.capabilities = getattr(
                self._delegate, "capabilities", RuntimeCapabilities(distributed=True, remote_nodes=True)
            )

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        """Single-node escape hatch; graph parallelism uses ``execute_graph``."""

        if self._delegate is not None and hasattr(self._delegate, "execute"):
            return self._delegate.execute(node, inputs, ctx)
        return node.step(inputs, ctx)

    def execute_graph(
        self,
        graph: Any,
        inputs: Mapping[str, Any],
        ctx: Optional[Dict[str, Any]],
        execute_node: Optional[ExecuteNode] = None,
    ) -> Dict[str, Any]:
        """Run a graph using its dependency levels."""

        if self._delegate is not None and hasattr(self._delegate, "execute_graph"):
            return self._delegate.execute_graph(graph, inputs, ctx, execute_node)

        outputs: Dict[str, Any] = dict(inputs)
        shared: Dict[str, Any] = {} if ctx is None else ctx
        run_node: ExecuteNode = execute_node or (
            lambda name, node_inputs, context: self.execute(
                graph.nodes[name], node_inputs, context
            )
        )
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for level in graph.levels():
                node_inputs = {
                    name: graph.node_inputs(name, outputs) for name in level
                }
                futures = {
                    name: pool.submit(run_node, name, node_inputs[name], shared)
                    for name in level
                }
                try:
                    for name, future in futures.items():
                        outputs[name] = future.result()
                except Exception:
                    for future in futures.values():
                        future.cancel()
                    wait(list(futures.values()), timeout=1)
                    raise
        return {name: outputs[name] for name in graph.order()}


__all__ = ["ClusterRuntime", "ExecuteNode"]
