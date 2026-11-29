"""Compatibility shim: the backend catalogue lives in :mod:`nexus.capabilities`."""
from .capabilities import TARGET_BACKENDS, BackendSpec, adapter_slots, summary, supports, vla_slots, wam_slots
__all__ = ["TARGET_BACKENDS", "BackendSpec", "adapter_slots", "summary", "supports", "vla_slots", "wam_slots"]
