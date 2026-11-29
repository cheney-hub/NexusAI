"""Pluggable registry for Vision-Language-Action backends.

The four well-known backend names are registered as *adapter slots*: they
are discoverable and loadable, but real weights/drivers must be supplied by
the caller. Registering a factory with a working ``infer`` is enough to make
a backend usable inside a :class:`~nexus.core.graph.Graph`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..backends import vla_slots
from ..capabilities import CapabilityReport, negotiate
from ..plugins import register_all
from ..state import StatefulMixin

Factory = Callable[..., "VLAModel"]
BUILTIN_SLOTS = vla_slots()


class VLAModel(StatefulMixin):
    """Base interface returned by :meth:`VLARegistry.load`."""

    name = "model"
    capabilities: Tuple[str, ...] = ()

    def infer(self, observation: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.infer() is not implemented")

    def infer_chunk(self, observation: Any, **kwargs: Any) -> Any:
        """Return an :class:`ActionChunk`; adapters may override for real chunks."""

        from .adapters import ActionChunk

        return ActionChunk([self.infer(observation, **kwargs)])

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionVLAModel(VLAModel):
    """Adapt a plain callable into a VLA model."""

    def __init__(self, fn: Callable[[Any], Any], name: str = "function") -> None:
        self.fn = fn
        self.name = name

    def infer(self, observation: Any) -> Any:
        return self.fn(observation)


class AdapterSlot(VLAModel):
    """Reserved backend slot; replace it by registering a real factory."""

    def __init__(self, name: str) -> None:
        self.name = name

    def infer(self, observation: Any) -> Any:
        raise NotImplementedError(
            f"VLA backend {self.name!r} is an adapter slot only; "
            "register a factory via VLARegistry.register() to provide inference"
        )


class VLARegistry:
    """Name -> factory registry with decorator support."""

    def __init__(self, *, load_plugins: bool = False) -> None:
        self._factories: Dict[str, Factory] = {}
        self._slots = set(BUILTIN_SLOTS)
        self.plugin_errors: List[str] = []
        self.last_negotiation: Optional[CapabilityReport] = None
        for name in BUILTIN_SLOTS:
            self._factories[name] = self._slot_factory(name)
        if load_plugins:
            self.discover_plugins()

    @staticmethod
    def _slot_factory(name: str) -> Factory:
        def factory(**kwargs: Any) -> VLAModel:
            return AdapterSlot(name)

        return factory

    def register(self, name: str, factory: Optional[Factory] = None) -> Any:
        """Register ``factory`` under ``name``; usable as a decorator."""
        if not name or not isinstance(name, str):
            raise ValueError("adapter name must be a non-empty string")

        def decorate(implementation: Factory) -> Factory:
            if not callable(implementation):
                raise TypeError("VLA factory must be callable")
            self._factories[name] = implementation
            self._slots.discard(name)
            return implementation

        return decorate(factory) if factory is not None else decorate

    def discover_plugins(self) -> Tuple[List[str], List[str]]:
        """Register entry points from the ``nexus.vla`` group.

        Discovery is opt-in so the built-in slot list stays deterministic.
        Callers that want external adapters can use this explicitly, typically
        from CLI tooling or application startup.
        """

        registered, errors = register_all(self.register, "nexus.vla")
        self.plugin_errors.extend(errors)
        return registered, errors

    def load(
        self,
        name: str,
        *,
        require_capabilities: Iterable[str] = (),
        strict: bool = True,
        **kwargs: Any,
    ) -> VLAModel:
        """Build a model, optionally enforcing declared capabilities."""
        if name not in self._factories:
            available = ", ".join(self.list())
            raise KeyError(f"unknown VLA backend {name!r}; available: {available}")
        model = self._factories[name](**kwargs)
        if not isinstance(model, VLAModel):
            raise TypeError(f"factory for {name!r} must return a VLAModel")
        self.last_negotiation = negotiate(
            adapter=model,
            backend_name=name,
            required=require_capabilities,
            strict=strict,
        )
        return model

    def list(self) -> List[str]:
        return sorted(self._factories)

    def is_slot(self, name: str) -> bool:
        """Return True when a name has a slot but no real implementation."""
        return name in self._slots


registry = VLARegistry()
