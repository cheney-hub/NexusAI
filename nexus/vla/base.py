"""Canonical Vision-Language-Action adapters and registry (stdlib only)."""
from __future__ import annotations
import json, urllib.error, urllib.request
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from ..capabilities import vla_slots
from ..registry import SlotRegistry
from ..state import StatefulMixin
from ..wam.base import _accepts, actions_as_list


def _infer_kwargs(model: Any, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only keywords the concrete ``infer`` implementation accepts."""
    return {name: value for name, value in kwargs.items() if _accepts(model.infer, name)}


class ActionChunk:
    """Consume a VLA action chunk one control tick at a time."""

    def __init__(self, actions: Iterable[Any]) -> None:
        self.actions, self.index = list(actions), 0

    def __len__(self) -> int:
        return max(0, len(self.actions) - self.index)
    def __bool__(self) -> bool:
        return len(self) > 0
    def next(self) -> Any:
        if self.index >= len(self.actions):
            raise StopIteration("action chunk is exhausted; request a new inference")
        action = self.actions[self.index]
        self.index += 1
        return action
    def reset(self) -> None:
        self.index = 0


class VLAModel(StatefulMixin):
    name = "model"
    capabilities: Tuple[str, ...] = ()

    def infer(self, observation: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.infer() is not implemented")

    def infer_chunk(self, observation: Any, **kwargs: Any) -> ActionChunk:
        return ActionChunk([self.infer(observation, **_infer_kwargs(self, kwargs))])

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionVLAModel(VLAModel):
    def __init__(self, fn: Callable[[Any], Any], name: str = "function") -> None:
        self.fn, self.name = fn, name

    def infer(self, observation: Any) -> Any:
        return self.fn(observation)


class Slot(VLAModel):
    """Reserved adapter slot; register a factory to provide inference."""

    name = "vla-slot"

    def __init__(self, name: str) -> None:
        self.name = name

    def infer(self, observation: Any) -> Any:
        raise NotImplementedError(
            f"VLA backend {self.name!r} is an adapter slot only; "
            "register a factory via VLARegistry.register() to provide inference")


class HTTPVLA(VLAModel):
    """Stdlib HTTP client; chunking is opt-in via ``chunked=True``."""

    name = "http-vla"
    _TIMEOUT, _CHUNK_SIZE, _RESPONSE_KEY = 30.0, 4, "action"

    def __init__(self, endpoint: str, instruction: Optional[str] = None,
                 unnorm_key: Optional[str] = None, chunked: bool = False) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must be an http:// or https:// URL")
        self.endpoint, self.instruction, self.unnorm_key = endpoint, instruction, unnorm_key
        self.chunked = bool(chunked)
        caps = ("sync-infer", "http", "vla.sync-infer", "vla.http")
        if self.chunked:
            caps += ("action-chunk", "vla.action-chunk")
        self.capabilities = caps

    def _payload(self, observation: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = dict(observation) if isinstance(observation, Mapping) else {"image": observation}
        if self.instruction is not None:
            payload.setdefault("instruction", self.instruction)
        if self.unnorm_key is not None:
            payload.setdefault("unnorm_key", self.unnorm_key)
        return payload

    def infer(self, observation: Any, timeout: Optional[float] = None) -> Any:
        body = json.dumps(self._payload(observation), ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(
                    request, timeout=self._TIMEOUT if timeout is None else float(timeout)) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLA endpoint returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"cannot reach VLA endpoint {self.endpoint}: {exc}") from exc
        if not isinstance(data, Mapping):
            return data
        if data.get("error"):
            raise RuntimeError(f"VLA endpoint error: {data['error']}")
        for key in (self._RESPONSE_KEY, "action", "actions", "output"):
            if key in data:
                return data[key]
        return dict(data)

    def infer_chunk(self, observation: Any, **kwargs: Any) -> ActionChunk:
        if not self.chunked:
            return super().infer_chunk(observation, **kwargs)
        call = _infer_kwargs(self, kwargs)
        return ActionChunk(actions_as_list(self.infer(observation, **call))[: self._CHUNK_SIZE])

Factory = Callable[..., VLAModel]
BUILTIN_SLOTS = vla_slots()


class VLARegistry:
    """Thin facade over the shared generic ``SlotRegistry``."""

    def __init__(self, *, load_plugins: bool = False) -> None:
        self._registry: SlotRegistry[VLAModel] = SlotRegistry(
            slots=BUILTIN_SLOTS, slot_factory=Slot, label="VLA backend",
            entry_point_group="nexus.vla", expected_type=VLAModel,
            load_plugins=load_plugins)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._registry, name)


registry = VLARegistry()
AdapterSlot, HTTPVLAModel = Slot, HTTPVLA

__all__ = ("ActionChunk AdapterSlot BUILTIN_SLOTS Factory FunctionVLAModel "
           "HTTPVLA HTTPVLAModel Slot VLAModel VLARegistry registry").split()
