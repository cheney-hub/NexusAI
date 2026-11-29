"""Backward-compatible re-export; canonical code lives in :mod:`nexus.wam.chunk`."""
from .chunk import AsyncPrefetcher  # noqa: F401
__all__ = ("AsyncPrefetcher",)
