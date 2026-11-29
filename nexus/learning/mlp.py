"""Compatibility shim: MLPPolicy lives in :mod:`nexus.learning.engine`."""

from .engine import MLPPolicy, softmax

__all__ = ["MLPPolicy", "softmax"]
