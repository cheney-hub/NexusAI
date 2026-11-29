"""Compatibility shim for the runtime registry (canonical: ``runtime.base``)."""
from .base import RuntimeRegistry, describe, describe_runtime, runtimes
__all__ = ["RuntimeRegistry", "describe", "describe_runtime", "runtimes"]
