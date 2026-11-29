"""Registry and opt-in plugin discovery for graph runtime backends."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from ..plugins import register_all
from .protocol import RuntimeCapabilities, capabilities_of

Factory = Callable[..., Any]


class RuntimeRegistry:
    """Name -> runtime factory registry."""

    def __init__(self) -> None:
        self._factories: Dict[str, Factory] = {}
        self._capabilities: Dict[str, RuntimeCapabilities] = {}
        self.plugin_errors: List[str] = []

    def register(
        self, name: str, factory: Optional[Factory] = None, *, capabilities: Optional[RuntimeCapabilities] = None
    ) -> Any:
        if not name or not isinstance(name, str):
            raise ValueError("runtime name must be a non-empty string")

        def decorate(implementation: Factory) -> Factory:
            if not callable(implementation):
                raise TypeError("runtime factory must be callable")
            self._factories[name] = implementation
            self._capabilities[name] = capabilities or RuntimeCapabilities(
                sequential=True, parallel=True, distributed=True, remote_nodes=True
            )
            return implementation

        return decorate(factory) if factory is not None else decorate

    def discover_plugins(self) -> Tuple[List[str], List[str]]:
        """Register entry points from the ``nexus.runtime`` group."""

        registered, errors = register_all(self.register, "nexus.runtime")
        self.plugin_errors.extend(errors)
        return registered, errors

    def get(self, name: str) -> Optional[Factory]:
        return self._factories.get(name)

    def create(self, name: str, **kwargs: Any) -> Any:
        factory = self.get(name)
        if factory is None:
            available = ", ".join(self.list())
            raise KeyError(f"unknown runtime {name!r}; available: {available}")
        return factory(**kwargs)

    def capabilities(self, name: str) -> Optional[RuntimeCapabilities]:
        return self._capabilities.get(name)

    def describe(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "capabilities": self._capabilities[name].to_tuple(),
            }
            for name in sorted(self._factories)
        ]

    def list(self) -> List[str]:
        return sorted(self._factories)


runtimes = RuntimeRegistry()


def describe(runtime: Any) -> Dict[str, Any]:
    """Describe a runtime instance without assuming a concrete base class."""

    return {
        "name": getattr(runtime, "name", type(runtime).__name__),
        "capabilities": capabilities_of(runtime).to_tuple(),
    }


describe_runtime = describe

__all__ = ["RuntimeRegistry", "describe", "describe_runtime", "runtimes"]
