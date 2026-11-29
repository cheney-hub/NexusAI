"""Practical, dependency-free adapters for real VLA inference services.

These helpers do not pretend to bundle model weights. They connect NexusAI
graphs to services that already expose a real VLA backend, for example the
official OpenVLA REST server or any compatible HTTP policy endpoint.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Mapping, Optional

from ..wam.core import actions_as_list
from .registry import VLAModel


class ActionChunk:
    """Consume an action chunk returned by a VLA policy one step at a time."""

    def __init__(self, actions: Iterable[Any]) -> None:
        self.actions = list(actions)
        self.index = 0

    def __len__(self) -> int:
        return max(0, len(self.actions) - self.index)

    def __bool__(self) -> bool:
        return len(self) > 0

    def next(self) -> Any:
        """Return the next action, or raise when the chunk is exhausted."""
        if self.index >= len(self.actions):
            raise StopIteration("action chunk is exhausted; request a new inference")
        action = self.actions[self.index]
        self.index += 1
        return action

    def reset(self) -> None:
        self.index = 0


class HTTPVLAModel(VLAModel):
    """Call a VLA inference HTTP endpoint using only the standard library.

    Payload compatibility:

    * a mapping observation is forwarded as-is
    * any other observation is sent as ``{"image": observation}``
    * ``instruction`` and ``unnorm_key`` are injected when configured

    The response may be ``{"action": ...}``, ``{"actions": ...}`` or a raw
    JSON value.
    """

    name = "http-vla"
    # ``action-chunk`` is opt-in: the base HTTP protocol returns one action.
    capabilities = ("sync-infer", "http", "vla.sync-infer", "vla.http")

    def __init__(
        self,
        endpoint: str,
        *,
        instruction: Optional[str] = None,
        unnorm_key: Optional[str] = None,
        response_key: str = "action",
        timeout: float = 30.0,
        headers: Optional[Mapping[str, str]] = None,
        chunked: bool = False,
        chunk_size: int = 4,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must be an http:// or https:// URL")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.endpoint = endpoint
        self.instruction = instruction
        self.unnorm_key = unnorm_key
        self.response_key = response_key
        self.timeout = timeout
        self.headers = dict(headers or {})
        self.chunked = bool(chunked)
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if self.chunked:
            # The caller asserts the endpoint returns a real action array.
            self.capabilities = (
                "sync-infer", "http", "action-chunk",
                "vla.sync-infer", "vla.http", "vla.action-chunk",
            )

    def _payload(self, observation: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = (
            dict(observation) if isinstance(observation, Mapping) else {"image": observation}
        )
        if self.instruction is not None:
            payload.setdefault("instruction", self.instruction)
        if self.unnorm_key is not None:
            payload.setdefault("unnorm_key", self.unnorm_key)
        return payload

    def infer(self, observation: Any) -> Any:
        """POST an observation and return the predicted action."""
        body = json.dumps(self._payload(observation), ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.headers}
        request = urllib.request.Request(self.endpoint, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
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
        for key in (self.response_key, "action", "actions", "output"):
            if key in data:
                return data[key]
        return dict(data)

    def infer_chunk(self, observation: Any, **kwargs: Any) -> Any:
        """Return a real chunk when ``chunked=True``; otherwise wrap one action."""

        if not self.chunked:
            return super().infer_chunk(observation, **kwargs)
        value = self.infer(observation, **kwargs)
        return ActionChunk(actions_as_list(value)[: self.chunk_size])
