"""A small, deterministic directed graph runtime (no third-party deps)."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from ..runtime.local import LocalRuntime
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

    def order(self) -> List[str]:
        """Return node names in dependency order; raise on cycles."""
        indegree = {name: 0 for name in self.nodes}
        successors: Dict[str, List[str]] = defaultdict(list)
        for (src, dst), _ in self.edges.items():
            if src in self.nodes:
                indegree[dst] += 1
                successors[src].append(dst)

        queue = deque(name for name, degree in indegree.items() if degree == 0)
        result: List[str] = []
        while queue:
            name = queue.popleft()
            result.append(name)
            for child in successors[name]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(result) != len(self.nodes):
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

    def describe(self) -> Dict[str, Any]:
        """Return an introspectable description of the graph."""
        return {
            "name": self.name,
            "nodes": list(self.nodes),
            "edges": [
                {"from": src, "to": dst, "key": key}
                for (src, dst), key in self.edges.items()
            ],
            "order": self.order(),
        }

    def run(
        self,
        inputs: Optional[Mapping[str, Any]] = None,
        *,
        ctx: Optional[Dict[str, Any]] = None,
        runtime: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run the graph and return ``{node_name: output}``.

        ``runtime`` may be any object exposing ``execute(node, inputs, ctx)``.
        """
        supplied = dict(inputs or {})
        shared = {} if ctx is None else ctx
        executor = runtime or LocalRuntime()

        self.validate(supplied)
        order = self.order()
        outputs: Dict[str, Any] = dict(supplied)
        for name in order:
            node_inputs = {port: outputs[src] for src, port in self._incoming[name]}
            try:
                outputs[name] = executor.execute(self.nodes[name], node_inputs, shared)
            except NexusError:
                raise
            except Exception as exc:
                raise NodeExecutionError(f"node {name!r} failed: {exc}") from exc
        return {name: outputs[name] for name in order}

    def __call__(self, inputs: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        return self.run(inputs, **kwargs)

    def __repr__(self) -> str:
        return f"Graph(name={self.name!r}, nodes={len(self.nodes)}, edges={len(self.edges)})"
