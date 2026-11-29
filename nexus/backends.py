"""Target backend catalogue with explicit implementation status.

The README vision lists the backends NexusAI intends to connect. This
module keeps that list in code so documentation and runtime cannot drift:
``slot`` means a discoverable adapter slot, ``planned`` means no code yet.

Capabilities make the catalogue machine-readable: callers can select only
backends that support, for example, action chunks or a WAM interaction
program instead of parsing documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class BackendSpec:
    name: str
    label: str
    category: str
    status: str  # "slot" or "planned"
    note: str = ""
    capabilities: Tuple[str, ...] = field(default_factory=tuple)
    programs: Tuple[str, ...] = field(default_factory=tuple)


TARGET_BACKENDS: Dict[str, BackendSpec] = {
    "lingbot-vla": BackendSpec(
        "lingbot-vla",
        "LingBot-VLA",
        "vla",
        "slot",
        capabilities=("vision-language-action", "action-chunk"),
    ),
    "openvla": BackendSpec(
        "openvla",
        "OpenVLA",
        "vla",
        "slot",
        capabilities=("vision-language-action", "action-chunk", "rest"),
    ),
    "pi0": BackendSpec(
        "pi0",
        "π0",
        "vla",
        "slot",
        capabilities=("vision-language-action", "action-chunk", "flow-matching", "rtc"),
    ),
    "gr00t": BackendSpec(
        "gr00t",
        "NVIDIA GR00T",
        "vla",
        "slot",
        capabilities=("vision-language-action", "action-chunk", "embodiment"),
    ),
    "openwam": BackendSpec(
        "openwam",
        "OpenWAM",
        "wam",
        "slot",
        capabilities=("world-action-model", "dynamics", "counterfactual"),
        programs=("video_then_action", "action_then_video", "joint", "decoupled", "idm", "fdm"),
    ),
    "fast-wam": BackendSpec(
        "fast-wam",
        "Fast-WAM",
        "wam",
        "slot",
        capabilities=("world-action-model", "low-latency", "fast-mode"),
        programs=("video_then_action", "joint", "idm"),
    ),
    "cosmos3": BackendSpec(
        "cosmos3",
        "NVIDIA Cosmos 3",
        "wam",
        "slot",
        capabilities=("world-action-model", "video-joint-prediction", "lora"),
        programs=("joint", "video_then_action"),
    ),
    "lawam": BackendSpec(
        "lawam",
        "LaWAM",
        "wam",
        "slot",
        capabilities=("world-action-model", "latent-dynamics", "flow-matching"),
        programs=("joint", "idm"),
    ),
    "long-wam": BackendSpec(
        "long-wam",
        "Long-WAM",
        "wam",
        "slot",
        capabilities=("world-action-model", "long-context", "video-joint-prediction"),
        programs=("idm", "joint"),
    ),
    "rlinf": BackendSpec(
        "rlinf",
        "RLinf",
        "training",
        "planned",
        capabilities=("distributed-training", "ppo", "grpo", "hybrid-pipeline"),
    ),
    "lerobot": BackendSpec(
        "lerobot",
        "LeRobot",
        "robotics",
        "planned",
        capabilities=("datasets", "remote-inference", "rtc", "evaluation"),
    ),
    "isaaclab": BackendSpec(
        "isaaclab",
        "IsaacLab",
        "simulation",
        "planned",
        capabilities=("vectorized-simulation", "vla-post-training"),
    ),
}


def _slots(category: str) -> Tuple[str, ...]:
    return tuple(
        name
        for name, spec in TARGET_BACKENDS.items()
        if spec.category == category and spec.status == "slot"
    )


def vla_slots() -> Tuple[str, ...]:
    """Names of VLA backends that have a real adapter slot."""
    return _slots("vla")


def wam_slots() -> Tuple[str, ...]:
    """Names of WAM backends that have a real adapter slot."""
    return _slots("wam")


def adapter_slots() -> Tuple[str, ...]:
    """Every discoverable adapter slot, across VLA and WAM categories."""
    return tuple(
        name
        for name, spec in TARGET_BACKENDS.items()
        if spec.status == "slot" and spec.category in ("vla", "wam")
    )


def summary() -> Dict[str, str]:
    """Map backend name to its current status."""
    return {name: spec.status for name, spec in TARGET_BACKENDS.items()}


def supports(capability: str) -> Tuple[str, ...]:
    """Return backend names advertising ``capability``."""
    return tuple(
        name for name, spec in TARGET_BACKENDS.items() if capability in spec.capabilities
    )
