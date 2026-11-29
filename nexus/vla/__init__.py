"""Vision-Language-Action backend registry and practical adapters."""

from .adapters import ActionChunk, HTTPVLAModel
from .registry import (
    AdapterSlot,
    BUILTIN_SLOTS,
    FunctionVLAModel,
    VLAModel,
    VLARegistry,
    registry,
)

__all__ = [
    "ActionChunk",
    "AdapterSlot",
    "BUILTIN_SLOTS",
    "FunctionVLAModel",
    "HTTPVLAModel",
    "VLAModel",
    "VLARegistry",
    "registry",
]
