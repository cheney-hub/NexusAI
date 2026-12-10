"""Generic name -> factory registry shared by runtime, VLA and WAM adapters."""
from __future__ import annotations
from typing import Any, Callable, Dict, Generic, Iterable, List, Optional, Tuple, TypeVar, Union

from .capabilities import CapabilityReport, negotiate
from .plugins import register_all

T = TypeVar("T")
Factory = Callable[..., T]
Types = Union[type, Tuple[type, ...]]


class Registry(Generic[T]):
    """Decorator-friendly factory registry with opt-in plugin discovery."""

    def __init__(
        self, *, label: str = "item", entry_point_group: str = "", load_plugins: bool = False,
        expected_type: Optional[Types] = None, slots: Iterable[str] = (),
        slot_factory: Optional[Callable[[str], T]] = None,
    ) -> None:
        self.label = label
        self.entry_point_group = entry_point_group
        self.expected_type = expected_type
        self.plugin_errors: List[str] = []
        self.last_negotiation: Optional[CapabilityReport] = None
        self._factories: Dict[str, Factory] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._slots = set(slots)
        if slot_factory is not None:
            for slot in self._slots:
                built = slot_factory(slot)
                typed = self.expected_type is not None and isinstance(built, self.expected_type)
                self._factories[slot] = (built if not typed and callable(built)
                                         else (lambda value=built, **kwargs: value))
        if load_plugins:
            self.discover_plugins()

    def register(self, name: str, factory: Optional[Factory] = None, **metadata: Any) -> Any:
        if not name or not isinstance(name, str):
            raise ValueError("%s name must be a non-empty string" % self.label)

        def decorate(implementation: Factory) -> Factory:
            if not callable(implementation):
                raise TypeError("%s factory must be callable" % self.label)
            self._factories[name] = implementation
            self._metadata[name] = dict(metadata)
            self._slots.discard(name)
            return implementation

        return decorate(factory) if factory is not None else decorate

    def get(self, name: str) -> Optional[Factory]:
        return self._factories.get(name)

    def create(self, name: str, **kwargs: Any) -> T:
        implementation = self.get(name)
        if implementation is None:
            raise KeyError("unknown %s %r; available: %s" % (self.label, name, ", ".join(self.list())))
        item = implementation(**kwargs)
        if self.expected_type is not None and not isinstance(item, self.expected_type):
            expected = getattr(self.expected_type, "__name__", str(self.expected_type))
            raise TypeError("factory for %r must return a %s" % (name, expected))
        return item

    def load(self, name: str, *, require_capabilities: Iterable[str] = (),
             strict: bool = True, **kwargs: Any) -> T:
        item = self.create(name, **kwargs)
        # A built-in slot advertises the catalogue capabilities of the target
        # backend. A concrete adapter registered under the same name is
        # authoritative: merging catalogue capabilities would over-report what
        # it actually implements (e.g. an empty adapter "supporting" rtc).
        backend_name = name if name in self._slots else None
        self.last_negotiation = negotiate(adapter=item, backend_name=backend_name,
                                          required=require_capabilities, strict=strict)
        return item

    def list(self) -> List[str]:
        return sorted(self._factories)

    def is_slot(self, name: str) -> bool:
        return name in self._slots

    def metadata(self, name: str) -> Dict[str, Any]:
        return dict(self._metadata.get(name, {}))

    def describe(self) -> List[Dict[str, Any]]:
        return [dict(name=name, **self.metadata(name)) for name in self.list()]

    def discover_plugins(self, group: Optional[str] = None) -> Tuple[List[str], List[str]]:
        target = group or self.entry_point_group
        if not target:
            return [], []
        registered, errors = register_all(self.register, target)
        self.plugin_errors.extend(errors)
        return registered, errors


class SlotRegistry(Registry[T]):
    """Registry whose built-in names are placeholder adapter slots."""

    def __init__(
        self, slots: Iterable[str], slot_factory: Callable[[str], T], *,
        label: str = "adapter", entry_point_group: str = "", load_plugins: bool = False,
        expected_type: Optional[Types] = None,
    ) -> None:
        super().__init__(label=label, entry_point_group=entry_point_group,
                         load_plugins=load_plugins, expected_type=expected_type,
                         slots=slots, slot_factory=slot_factory)


__all__ = ["Factory", "Registry", "SlotRegistry"]
