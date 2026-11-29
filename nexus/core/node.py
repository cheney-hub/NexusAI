"""Nodes are the units of computation executed by a Graph."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class Node:
    """Base class for graph nodes.

    Override :meth:`step` to implement behaviour. ``inputs`` maps edge keys
    to upstream values; ``ctx`` is a mutable dict shared by the whole run.
    """

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or type(self).__name__

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.step() is not implemented")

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
