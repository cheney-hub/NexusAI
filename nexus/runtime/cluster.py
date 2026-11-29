"""Threaded parallel execution backend.

``ClusterRuntime`` now runs independent graph levels concurrently with a
``ThreadPoolExecutor``. This is deliberately process-free: nodes, observations
and model adapters do not need to be picklable, which matters for VLA clients.
For process- or GPU-level distribution, register an external runtime exposing
``execute(node, inputs, ctx)``; :meth:`Graph.run` already accepts it.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Mapping, Optional

from ..core.node import Node

ExecuteNode = Callable[[str, Dict[str, Any], Dict[str, Any]], Any]


class ClusterRuntime:
    """Execute nodes level-by-level, with each level running in parallel."""

    name = "cluster"

    def __init__(self, workers: Optional[int] = None, *, mode: str = "thread") -> None:
        if mode != "thread":
            raise ValueError("ClusterRuntime currently supports mode='thread' only")
        self.workers = workers or max(1, os.cpu_count() or 1)
        self.mode = mode

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        """Single-node escape hatch; graph parallelism uses ``execute_graph``."""

        return node.step(inputs, ctx)

    def execute_graph(
        self,
        graph: Any,
        inputs: Mapping[str, Any],
        ctx: Optional[Dict[str, Any]],
        execute_node: Optional[ExecuteNode] = None,
    ) -> Dict[str, Any]:
        """Run a graph using its dependency levels."""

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
                    name: {port: outputs[src] for src, port in graph._incoming[name]}
                    for name in level
                }
                futures = {
                    name: pool.submit(run_node, name, node_inputs[name], shared)
                    for name in level
                }
                for name, future in futures.items():
                    outputs[name] = future.result()
        return {name: outputs[name] for name in graph.order()}
