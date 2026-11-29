"""Execution backends."""

from .cluster import ClusterRuntime
from .local import LocalRuntime

# Descriptive alias: the implementation is a thread pool today.
ThreadRuntime = ClusterRuntime

__all__ = ["ClusterRuntime", "LocalRuntime", "ThreadRuntime"]
