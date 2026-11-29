"""Execution backends and their capability contracts."""

from .cluster import ClusterRuntime
from .local import LocalRuntime
from .protocol import Runtime, RuntimeCapabilities, capabilities_of
from .registry import RuntimeRegistry, describe, describe_runtime, runtimes

# Descriptive alias: the implementation is a thread pool today.
ThreadRuntime = ClusterRuntime

__all__ = [
    "ClusterRuntime",
    "LocalRuntime",
    "Runtime",
    "RuntimeCapabilities",
    "RuntimeRegistry",
    "ThreadRuntime",
    "capabilities_of",
    "describe",
    "describe_runtime",
    "runtimes",
]
