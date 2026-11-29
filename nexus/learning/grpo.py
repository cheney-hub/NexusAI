"""Compatibility shim: the GRPO factory lives in :mod:`nexus.learning.engine`."""

from .engine import GRPO, Policy

__all__ = ["GRPO", "Policy"]
