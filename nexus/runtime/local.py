"""In-process execution backend."""

from __future__ import annotations

from typing import Any, Dict

from ..core.node import Node


class LocalRuntime:
    """Execute nodes synchronously in the current process."""

    name = "local"

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return node.step(inputs, ctx)
