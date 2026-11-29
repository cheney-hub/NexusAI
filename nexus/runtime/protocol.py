"""Compatibility shim for the runtime protocol (canonical: ``runtime.base``)."""
from .base import CAPABILITY_VERSION, Runtime, RuntimeCapabilities, capabilities_of
__all__ = ["CAPABILITY_VERSION", "Runtime", "RuntimeCapabilities", "capabilities_of"]
