"""Nodes are the units of computation executed by a Graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional

from .errors import CheckpointError


@dataclass(frozen=True)
class NodeSpec:
    """Serializable description used by external/injected runtimes."""

    name: str
    kind: str
    module: Optional[str] = None
    qualname: Optional[str] = None
    version: str = "1"
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Node:
    """Base class for graph nodes.

    Override :meth:`step` to implement behaviour. ``inputs`` maps edge keys
    to upstream values; ``ctx`` is a mutable dict shared by the whole run.
    """

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or type(self).__name__

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.step() is not implemented")

    def spec(self) -> NodeSpec:
        """Return metadata an external runtime can schedule or reconstruct."""

        kind = type(self)
        return NodeSpec(
            name=self.name,
            kind=f"{kind.__module__}.{kind.__qualname__}",
            module=kind.__module__,
            qualname=kind.__qualname__,
        )

    def state_dict(self) -> Dict[str, Any]:
        """Optional checkpoint hook; stateless nodes return an empty dict."""

        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Optional checkpoint hook; stateless nodes ignore the payload."""

        if state:
            raise CheckpointError(
                f"{type(self).__name__} is stateless but received node state",
                node=self.name,
            )

    def __call__(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return self.step(inputs, ctx)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionNode(Node):
    """Wrap a plain callable as a node; edge keys become keyword arguments."""

    def __init__(self, fn: Callable[..., Any], name: Optional[str] = None) -> None:
        super().__init__(name or getattr(fn, "__name__", "function"))
        self.fn = fn

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return self.fn(**inputs)

    def spec(self) -> NodeSpec:
        fn = self.fn
        return NodeSpec(
            name=self.name,
            kind="nexus.core.node.FunctionNode",
            module=getattr(fn, "__module__", None),
            qualname=getattr(fn, "__qualname__", None),
        )


__all__ = ["FunctionNode", "Node", "NodeSpec"]
