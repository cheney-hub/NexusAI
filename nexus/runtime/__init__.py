"""Execution backends and their capability contracts (canonical: ``runtime.base``)."""
from .base import ClusterRuntime, LocalRuntime, Runtime, RuntimeCapabilities, RuntimeRegistry, capabilities_of, describe, describe_runtime, runtimes
ThreadRuntime = ClusterRuntime
__all__ = ["ClusterRuntime", "LocalRuntime", "Runtime", "RuntimeCapabilities", "RuntimeRegistry", "ThreadRuntime", "capabilities_of", "describe", "describe_runtime", "runtimes"]
