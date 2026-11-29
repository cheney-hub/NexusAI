"""Compatibility shim: the Gymnasium adapter lives in :mod:`nexus.learning.engine`."""

from .engine import GymEnvAdapter, _as_features, unpack_reset, unpack_step

__all__ = ["GymEnvAdapter", "unpack_reset", "unpack_step"]
