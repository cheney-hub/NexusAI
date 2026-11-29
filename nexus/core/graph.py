"""A small, deterministic directed graph runtime (no third-party deps)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from .errors import GraphValidationError, NexusError, NodeExecutionError
from .node import FunctionNode, Node

NodeLike = Union[Node, Callable[..., Any]]
Endpoint = Union[str, Node]


def _name(endpoint: Endpoint) -> str:
    return endpoint if isinstance(endpoint, str) else endpoint.name


class Graph:
    """Execute nodes in topological order.

    External values passed to :meth:`run` can be wired into nodes just like
    other nodes::

        g = Graph()
        g.add_node(FunctionNode(lambda x: x + 1, name="inc"))
        g.connect("x", "inc", key="x")
        g.run({"x": 1})  # {"inc": 2}
    """

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[Tuple[str, str], str] = {}  # (src, dst) -> dst kwarg key
        self._incoming: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def add_node(self, node: NodeLike, *, name: Optional[str] = None) -> Node:
        """Register a :class:`Node` or a plain callable."""
        if isinstance(node, Node):
            resolved = node
            if name is not None:
                resolved.name = name
        elif callable(node):
            resolved = FunctionNode(node, name=name)
        else:
            raise TypeError("add_node() expects a Node or a callable")
        if resolved.name in self.nodes:
            raise ValueError(f"duplicate node name: {resolved.name!r}")
        self.nodes[resolved.name] = resolved
        return resolved

    def connect(
        self, src: Endpoint, dst: Endpoint, *, key: Optional[str] = None
    ) -> "Graph":
        """Wire ``src`` into ``dst``; ``key`` is dst's kwarg name (defaults to src name)."""
        src_name, dst_name = _name(src), _name(dst)
        if dst_name not in self.nodes:
            raise ValueError(f"unknown destination node: {dst_name!r}")
        port = key or src_name
        self.edges[(src_name, dst_name)] = port
        self._incoming[dst_name] = [
            (source, kwarg)
            for source, kwarg in self._incoming[dst_name]
            if source != src_name
        ]
        self._incoming[dst_name].append((src_name, port))
        return self

    def node_inputs(
        self, name: str, outputs: Mapping[str, Any]
    ) -> Dict[str, Any]:
        """Resolve the kwarg mapping for ``name`` from a completed output map.

        External runtimes should use this instead of the private ``_incoming``
        structure. Unknown node names raise ``KeyError`` as with direct access.
        """

        if name not in self.nodes:
            raise KeyError(f"unknown graph node: {name!r}")
        return {port: outputs[src] for src, port in self._incoming[name]}

    def order(self) -> List[str]:
        """Return node names in dependency order; raise on cycles."""
        return [name for level in self.levels() for name in level]

    def levels(self) -> List[List[str]]:
        """Group nodes that have no dependencies on each other.

        A parallel runtime can execute every node in one level concurrently,
        then wait for the whole level before starting the next one. External
        inputs do not create dependencies, so they are available at level 0.
        """
        indegree = {name: 0 for name in self.nodes}
        successors: Dict[str, List[str]] = defaultdict(list)
        for (src, dst), _ in self.edges.items():
            if src in self.nodes and dst in self.nodes:
                indegree[dst] += 1
                successors[src].append(dst)

        current = [name for name in self.nodes if indegree[name] == 0]
        result: List[List[str]] = []
        while current:
            result.append(list(current))
            following: List[str] = []
            for name in current:
                for child in successors[name]:
                    indegree[child] -= 1
                    if indegree[child] == 0:
                        following.append(child)
            current = following
        if sum(len(level) for level in result) != len(self.nodes):
            raise GraphValidationError("cycle detected in graph")
        return result

    def validate(self, inputs: Optional[Mapping[str, Any]] = None) -> bool:
        """Check cycles, missing inputs and unimplemented nodes before running."""
        issues: List[str] = []
        try:
            self.order()
        except GraphValidationError as exc:
            issues.append(str(exc))

        supplied = inputs or {}
        external = {src for src, _ in self.edges if src not in self.nodes}
        missing = sorted(name for name in external if name not in supplied)
        if missing:
            issues.append("missing graph inputs: " + ", ".join(missing))

        for name, node in self.nodes.items():
            if type(node).step is Node.step:
                issues.append(f"node {name!r} does not implement step()")

        if issues:
            raise GraphValidationError("; ".join(issues))
        return True

    def describe(
        self, *, include_specs: bool = False, include_digest: bool = False
    ) -> Dict[str, Any]:
        """Return an introspectable description of the graph.

        The default output is unchanged from v0.6. ``include_specs`` exposes
        node metadata for remote runtimes; ``include_digest`` adds a stable
        structural hash useful for checkpoint and cache keys.
        """

        result: Dict[str, Any] = {
            "name": self.name,
            "nodes": list(self.nodes),
            "edges": [
                {"from": src, "to": dst, "key": key}
                for (src, dst), key in self.edges.items()
            ],
            "order": self.order(),
        }
        specs: Optional[Dict[str, Any]] = None
        if include_specs:
            specs = {name: node.spec().to_dict() for name, node in self.nodes.items()}
            result["specs"] = specs
        if include_digest:
            payload = {
                "name": self.name,
                "nodes": list(self.nodes),
                "edges": result["edges"],
                "specs": specs or {},
            }
            encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            result["digest"] = hashlib.sha256(encoded).hexdigest()[:16]
        return result

    def run(
        self,
        inputs: Optional[Mapping[str, Any]] = None,
        *,
        ctx: Optional[Dict[str, Any]] = None,
        runtime: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run the graph and return ``{node_name: output}``.

        ``runtime`` may expose ``execute(node, inputs, ctx)`` for sequential
        execution or ``execute_graph(graph, inputs, ctx, execute_node)`` for
        custom parallel scheduling.
        """
        supplied = dict(inputs or {})
        shared = {} if ctx is None else ctx
        # Imported lazily to keep ``nexus.runtime.base`` importable on its own:
        # runtime.local re-exports from runtime.base, which imports core.node.
        from ..runtime.local import LocalRuntime
        executor = runtime or LocalRuntime()

        self.validate(supplied)
        execute_graph = getattr(executor, "execute_graph", None)
        if callable(execute_graph):
            return execute_graph(
                self,
                supplied,
                shared,
                lambda name, node_inputs, context: self._execute_node(
                    executor, name, node_inputs, context
                ),
            )

        order = self.order()
        outputs: Dict[str, Any] = dict(supplied)
        for name in order:
            node_inputs = self.node_inputs(name, outputs)
            outputs[name] = self._execute_node(executor, name, node_inputs, shared)
        return {name: outputs[name] for name in order}

    def _execute_node(
        self,
        executor: Any,
        name: str,
        node_inputs: Dict[str, Any],
        shared: Dict[str, Any],
    ) -> Any:
        """Execute one node with consistent error wrapping for all runtimes."""

        try:
            return executor.execute(self.nodes[name], node_inputs, shared)
        except NexusError:
            raise
        except Exception as exc:
            raise NodeExecutionError(f"node {name!r} failed: {exc}") from exc

    def __call__(self, inputs: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        return self.run(inputs, **kwargs)

    def __repr__(self) -> str:
        return f"Graph(name={self.name!r}, nodes={len(self.nodes)}, edges={len(self.edges)})"
