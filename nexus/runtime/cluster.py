"""Distributed execution backend (interface only, not yet implemented)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..core.node import Node


class ClusterRuntime:
    """Reserve the runtime API; use :class:`LocalRuntime` for now."""

    name = "cluster"

    def __init__(self, workers: Optional[int] = None) -> None:
        self.workers = workers

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        raise NotImplementedError(
            "ClusterRuntime is a placeholder; use nexus.runtime.LocalRuntime"
        )
