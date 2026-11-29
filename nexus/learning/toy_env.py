"""Compatibility shim: BanditEnv lives in :mod:`nexus.learning.engine`."""

from .engine import BanditEnv

__all__ = ["BanditEnv"]
