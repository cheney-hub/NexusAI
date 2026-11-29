"""Vision-Language-Action backend registry."""

from .registry import (
    AdapterSlot,
    BUILTIN_SLOTS,
    FunctionVLAModel,
    VLAModel,
    VLARegistry,
    registry,
)

__all__ = [
    "AdapterSlot",
    "BUILTIN_SLOTS",
    "FunctionVLAModel",
    "VLAModel",
    "VLARegistry",
    "registry",
]
