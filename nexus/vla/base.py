"""Canonical Vision-Language-Action adapters and registry (stdlib only)."""
from __future__ import annotations
import email.utils, http.client, json, random, time, urllib.error, urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

from ..capabilities import vla_slots
from ..core.errors import InferenceError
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
    def __iter__(self) -> "ActionChunk":
        return self
    def __next__(self) -> Any:
        return self.next()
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
    """Stdlib HTTP client; chunking is opt-in via ``chunked=True``.

    Inference is read-only, so transient transport failures (timeouts, 429/5xx
    responses) can be retried safely. Retries are opt-in: real-time control
    loops usually want a fast fallback instead of a blocking retry.
    """

    name = "http-vla"
    _TIMEOUT, _CHUNK_SIZE, _RESPONSE_KEY = 30.0, 4, "action"
    _RETRY_STATUSES = frozenset((408, 425, 429, 500, 502, 503, 504))
    _MAX_ERROR_BODY = 4096

    def __init__(self, endpoint: str, instruction: Optional[str] = None,
                 unnorm_key: Optional[str] = None, chunked: bool = False, *,
                 timeout: Optional[float] = None, retries: int = 0,
                 retry_backoff: float = 0.2,
                 chunk_size: Optional[int] = None) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must be an http:// or https:// URL")
        if timeout is not None and float(timeout) <= 0:
            raise ValueError("timeout must be positive")
        if int(retries) < 0:
            raise ValueError("retries cannot be negative")
        if float(retry_backoff) < 0:
            raise ValueError("retry_backoff cannot be negative")
        if chunk_size is not None and int(chunk_size) < 1:
            raise ValueError("chunk_size must be at least 1")
        self.endpoint, self.instruction, self.unnorm_key = endpoint, instruction, unnorm_key
        self.chunked = bool(chunked)
        self.timeout = self._TIMEOUT if timeout is None else float(timeout)
        self.retries, self.retry_backoff = int(retries), float(retry_backoff)
        self.chunk_size = self._CHUNK_SIZE if chunk_size is None else int(chunk_size)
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

    def _request(self, observation: Any) -> urllib.request.Request:
        try:
            body = json.dumps(self._payload(observation), ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise InferenceError("cannot encode VLA request: %s" % exc,
                                 stage="vla") from exc
        return urllib.request.Request(
            self.endpoint, data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"})

    @staticmethod
    def _read_json(response: Any) -> Any:
        try:
            return json.loads(response.read().decode("utf-8"))
        except (UnicodeDecodeError, ValueError, http.client.HTTPException) as exc:
            raise InferenceError(
                "VLA endpoint returned an invalid or truncated response",
                stage="vla") from exc

    @staticmethod
    def _parse_retry_after(value: Any) -> Optional[float]:
        """Parse ``Retry-After`` as delta-seconds or an HTTP date."""
        text = str(value).strip()
        try:
            return float(text)
        except ValueError:
            pass
        try:
            moment = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if moment is None:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return (moment - datetime.now(timezone.utc)).total_seconds()

    def _retry_delay(self, exc: urllib.error.HTTPError, attempt: int) -> float:
        header = exc.headers.get("Retry-After") if exc.headers is not None else None
        if header:
            delay = self._parse_retry_after(header)
            if delay is not None:
                # Cap server hints: an unbounded Retry-After can stall a
                # control loop long past its usefulness.
                return max(0.0, min(delay, 5.0))
        # Full jitter spreads retries so many clients do not reconnect in
        # lockstep after a shared outage.
        ceiling = self.retry_backoff * (2 ** attempt)
        return random.uniform(0.0, ceiling) if ceiling > 0 else 0.0

    def infer(self, observation: Any, timeout: Optional[float] = None) -> Any:
        call_timeout = self.timeout if timeout is None else float(timeout)
        if call_timeout <= 0:
            raise ValueError("timeout must be positive")
        request = self._request(observation)
        data: Any = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=call_timeout) as response:
                    data = self._read_json(response)
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read(self._MAX_ERROR_BODY).decode("utf-8", errors="replace")
                error = InferenceError(
                    "VLA endpoint returned HTTP %d: %s" % (exc.code, detail),
                    stage="vla", retryable=exc.code in self._RETRY_STATUSES,
                    details={"status": exc.code, "endpoint": self.endpoint})
                if exc.code not in self._RETRY_STATUSES or attempt >= self.retries:
                    raise error from exc
                time.sleep(self._retry_delay(exc, attempt))
            except (urllib.error.URLError, http.client.HTTPException,
                    TimeoutError, ConnectionError, OSError) as exc:
                error = InferenceError(
                    "cannot reach VLA endpoint %s: %s" % (self.endpoint, exc),
                    stage="vla", retryable=True,
                    details={"endpoint": self.endpoint})
                if attempt >= self.retries:
                    raise error from exc
                # Reuse the same jittered backoff; there is no Retry-After hint
                # on transport failures.
                time.sleep(random.uniform(0.0, self.retry_backoff * (2 ** attempt))
                           if self.retry_backoff > 0 else 0.0)
        if not isinstance(data, Mapping):
            return data
        if data.get("error"):
            raise InferenceError("VLA endpoint error: %s" % data["error"], stage="vla")
        for key in dict.fromkeys((self._RESPONSE_KEY, "action", "actions", "output")):
            if key in data:
                return data[key]
        return dict(data)

    def infer_chunk(self, observation: Any, **kwargs: Any) -> ActionChunk:
        if not self.chunked:
            return super().infer_chunk(observation, **kwargs)
        size = kwargs.pop("chunk_size", self.chunk_size)
        try:
            size = int(size)
        except (TypeError, ValueError) as exc:
            raise ValueError("chunk_size must be an integer") from exc
        if size < 1:
            raise ValueError("chunk_size must be at least 1")
        call = _infer_kwargs(self, kwargs)
        return ActionChunk(actions_as_list(self.infer(observation, **call))[:size])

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
