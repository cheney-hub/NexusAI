"""Compatibility shim: Trainer lives in :mod:`nexus.learning.engine`."""

from .engine import Trainer, linear_sgd_step

__all__ = ["Trainer", "linear_sgd_step"]
