"""Target backend catalogue with explicit implementation status.

The README vision lists the backends NexusAI intends to connect. This
module keeps that list in code so documentation and runtime cannot drift:
``slot`` means a discoverable adapter slot, ``planned`` means no code yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class BackendSpec:
    name: str
    label: str
    category: str
    status: str  # "slot" or "planned"
    note: str = ""


TARGET_BACKENDS: Dict[str, BackendSpec] = {
    "lingbot-vla": BackendSpec("lingbot-vla", "LingBot-VLA", "vla", "slot"),
    "openvla": BackendSpec("openvla", "OpenVLA", "vla", "slot"),
    "pi0": BackendSpec("pi0", "π0", "vla", "slot"),
    "gr00t": BackendSpec("gr00t", "NVIDIA GR00T", "vla", "slot"),
    "rlinf": BackendSpec("rlinf", "RLinf", "training", "planned"),
    "lerobot": BackendSpec("lerobot", "LeRobot", "robotics", "planned"),
    "isaaclab": BackendSpec("isaaclab", "IsaacLab", "simulation", "planned"),
}


def vla_slots() -> Tuple[str, ...]:
    """Names of VLA backends that have a real adapter slot."""
    return tuple(
        name
        for name, spec in TARGET_BACKENDS.items()
        if spec.category == "vla" and spec.status == "slot"
    )


def summary() -> Dict[str, str]:
    """Map backend name to its current status."""
    return {name: spec.status for name, spec in TARGET_BACKENDS.items()}
