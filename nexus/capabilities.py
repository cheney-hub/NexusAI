"""Capability negotiation and the target backend catalogue (stdlib only)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Tuple, Union

if TYPE_CHECKING:
    from .core.errors import CapabilityError

CAPABILITY_VERSION = "nexus-capabilities-v1"


def _error(message: str, details: Optional[Dict[str, Any]] = None) -> Exception:
    from .core.errors import CapabilityError  # lazy: core imports the runtime layer
    return CapabilityError(message, details=details or {})


def __getattr__(name: str) -> Any:
    if name == "CapabilityError":
        from .core.errors import CapabilityError
        return CapabilityError
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


@dataclass(frozen=True)
class BackendSpec:
    name: str
    label: str
    category: str
    status: str  # "slot" or "planned"
    note: str = ""
    capabilities: Tuple[str, ...] = field(default_factory=tuple)
    programs: Tuple[str, ...] = field(default_factory=tuple)


def _spec(name: str, label: str, category: str, status: str,
          caps: str = "", programs: str = "") -> Tuple[str, BackendSpec]:
    split = lambda value: tuple(value.split()) if value else ()
    return name, BackendSpec(name, label, category, status,
                             capabilities=split(caps), programs=split(programs))


_ROWS = (
    ("lingbot-vla", "LingBot-VLA", "vla", "slot", "vision-language-action action-chunk", ""),
    ("openvla", "OpenVLA", "vla", "slot", "vision-language-action action-chunk rest", ""),
    ("pi0", "π0", "vla", "slot", "vision-language-action action-chunk flow-matching rtc", ""),
    ("gr00t", "NVIDIA GR00T", "vla", "slot", "vision-language-action action-chunk embodiment", ""),
    ("openwam", "OpenWAM", "wam", "slot", "world-action-model dynamics counterfactual",
     "video_then_action action_then_video joint decoupled idm fdm"),
    ("fast-wam", "Fast-WAM", "wam", "slot", "world-action-model low-latency fast-mode",
     "video_then_action joint idm"),
    ("cosmos3", "NVIDIA Cosmos 3", "wam", "slot", "world-action-model video-joint-prediction lora",
     "joint video_then_action"),
    ("lawam", "LaWAM", "wam", "slot", "world-action-model latent-dynamics flow-matching", "joint idm"),
    ("long-wam", "Long-WAM", "wam", "slot", "world-action-model long-context video-joint-prediction",
     "idm joint"),
    ("rlinf", "RLinf", "training", "planned", "distributed-training ppo grpo hybrid-pipeline", ""),
    ("lerobot", "LeRobot", "robotics", "planned", "datasets remote-inference rtc evaluation", ""),
    ("isaaclab", "IsaacLab", "simulation", "planned", "vectorized-simulation vla-post-training", ""),
)
TARGET_BACKENDS: Dict[str, BackendSpec] = dict(_spec(*row) for row in _ROWS)


def _slots(category: str) -> Tuple[str, ...]:
    return tuple(n for n, s in TARGET_BACKENDS.items()
                 if s.category == category and s.status == "slot")


def vla_slots() -> Tuple[str, ...]: return _slots("vla")
def wam_slots() -> Tuple[str, ...]: return _slots("wam")
def adapter_slots() -> Tuple[str, ...]: return tuple(n for n, s in TARGET_BACKENDS.items() if s.status == "slot" and s.category in ("vla", "wam"))
def summary() -> Dict[str, str]: return {n: s.status for n, s in TARGET_BACKENDS.items()}
def supports(capability_name: str) -> Tuple[str, ...]:
    return tuple(n for n, s in TARGET_BACKENDS.items()
                 if s.status == "slot" and capability_name in s.capabilities)
def capability(group: str, name: str) -> str: return f"{group}.{name}"


def _coerce_capabilities(value: Any) -> Tuple[str, ...]:
    """Normalise a capability declaration into a tuple of names.

    Handles capability objects (``to_tuple``/``as_tuple``), iterables, and a
    bare string (one capability name, not one character per name).
    """
    if value is None:
        return ()
    for method in ("to_tuple", "as_tuple"):
        converter = getattr(value, method, None)
        if callable(converter):
            return tuple(str(item) for item in converter())
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Iterable):
        return tuple(str(item) for item in value)
    return (str(value),)


def _as_tuple(values: Optional[Iterable[str]]) -> Tuple[str, ...]:
    return _coerce_capabilities(values)


def _runtime_capabilities(runtime: Any) -> Tuple[str, ...]:
    if runtime is None:
        return ()
    return _coerce_capabilities(getattr(runtime, "capabilities", ()))


class CapabilitySet:
    """Frozen set of capability strings with explicit requirement checks."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        self._values = frozenset(_as_tuple(values))

    def supports(self, name: str) -> bool:
        return str(name) in self._values

    def require(self, *names: str) -> "CapabilitySet":
        missing = sorted(n for n in names if not self.supports(n))
        if missing:
            raise _error("missing required capabilities: " + ", ".join(missing), {"missing": missing})
        return self

    def union(self, other: Union[Iterable[str], "CapabilitySet"]) -> "CapabilitySet":
        values = other.to_tuple() if isinstance(other, CapabilitySet) else _as_tuple(other)
        return CapabilitySet(self._values.union(values))

    def to_tuple(self) -> Tuple[str, ...]:
        return tuple(sorted(self._values))

    def __contains__(self, name: object) -> bool:
        return str(name) in self._values

    def __iter__(self):
        return iter(sorted(self._values))

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return "CapabilitySet(%r)" % (list(sorted(self._values)),)


@dataclass(frozen=True)
class CapabilityReport:
    """Machine-readable result of a capability negotiation."""

    protocol_version: str
    adapter: Tuple[str, ...] = ()
    backend: Tuple[str, ...] = ()
    runtime: Tuple[str, ...] = ()
    required: Tuple[str, ...] = ()
    satisfied: bool = True
    missing: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return dict(protocol_version=self.protocol_version, adapter=list(self.adapter),
                    backend=list(self.backend), runtime=list(self.runtime),
                    required=list(self.required), satisfied=self.satisfied,
                    missing=list(self.missing))


def capability_report(
    *, adapter: Any = None, backend: Any = None, runtime: Any = None,
    required: Iterable[str] = (), backend_name: Optional[str] = None,
) -> CapabilityReport:
    """Combine capability sources and report which required names are missing."""
    if backend is not None:
        if isinstance(backend, str):
            spec = TARGET_BACKENDS.get(backend)
            backend_caps = (spec.capabilities if spec is not None and spec.status == "slot"
                            else (backend,) if spec is None else ())
        else:
            backend_caps = _coerce_capabilities(getattr(backend, "capabilities", backend))
    elif backend_name is not None:
        spec = TARGET_BACKENDS.get(backend_name)
        backend_caps = spec.capabilities if spec is not None and spec.status == "slot" else ()
    else:
        backend_caps = ()
    adapter_caps = _coerce_capabilities(getattr(adapter, "capabilities", ()))
    runtime_caps = _runtime_capabilities(runtime)
    available = CapabilitySet(adapter_caps + backend_caps + runtime_caps)
    required_tuple = _as_tuple(required)
    missing = tuple(sorted(n for n in required_tuple if n not in available))
    return CapabilityReport(CAPABILITY_VERSION, adapter_caps, backend_caps,
                            runtime_caps, required_tuple, not missing, missing)


def negotiate(
    *, adapter: Any = None, backend: Any = None, runtime: Any = None,
    required: Iterable[str] = (), backend_name: Optional[str] = None,
    strict: bool = True,
) -> CapabilityReport:
    """Build a report and optionally raise :class:`CapabilityError`."""
    report = capability_report(adapter=adapter, backend=backend, runtime=runtime,
                               required=required, backend_name=backend_name)
    if strict and not report.satisfied:
        raise _error("missing required capabilities: " + ", ".join(report.missing), report.to_dict())
    return report


__all__ = ["CAPABILITY_VERSION", "TARGET_BACKENDS", "BackendSpec", "CapabilityError",
           "CapabilityReport", "CapabilitySet", "adapter_slots", "capability",
           "capability_report", "negotiate", "summary", "supports", "vla_slots", "wam_slots"]
