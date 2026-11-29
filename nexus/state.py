"""Session-scoped state contracts for long-horizon WAM/VLA policies.

The v0.6 WAM composition cached latents in one unkeyed slot. That works for a
single synchronous episode but silently leaks state across sessions, workers or
interleaved robot tasks. This module adds a small stdlib-only state layer that
adapters can opt into without changing the existing one-shot interfaces.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Dict, Mapping, Optional, Protocol

SessionId = str
DEFAULT_SESSION: SessionId = "default"


def normalize_session(session: Optional[SessionId]) -> SessionId:
    """Return a stable string key for an optional session identifier."""

    return DEFAULT_SESSION if session is None else str(session)


class PolicyState(Protocol):
    """Optional lifecycle contract for stateful adapters."""

    def reset(self, session: Optional[SessionId] = None) -> None:
        ...

    def state_dict(self) -> Dict[str, Any]:
        ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        ...


class StateStore(Protocol):
    """Namespaced key/value storage keyed by session."""

    def get(self, session: Optional[SessionId], key: str, default: Any = None) -> Any:
        ...

    def set(self, session: Optional[SessionId], key: str, value: Any) -> None:
        ...

    def clear(self, session: Optional[SessionId] = None) -> None:
        ...

    def state_dict(self) -> Dict[str, Any]:
        ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        ...


class InMemoryStateStore:
    """Thread-safe-by-GIL, copy-on-read implementation of :class:`StateStore`."""

    def __init__(self) -> None:
        self._data: Dict[str, Dict[str, Any]] = defaultdict(dict)

    def get(self, session: Optional[SessionId], key: str, default: Any = None) -> Any:
        value = self._data[normalize_session(session)].get(key, default)
        return copy.deepcopy(value)

    def set(self, session: Optional[SessionId], key: str, value: Any) -> None:
        self._data[normalize_session(session)][key] = copy.deepcopy(value)

    def clear(self, session: Optional[SessionId] = None) -> None:
        if session is None:
            self._data.clear()
        else:
            self._data.pop(normalize_session(session), None)

    def state_dict(self) -> Dict[str, Any]:
        return {"format": "nexus-state-v1", "sessions": copy.deepcopy(dict(self._data))}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        sessions = state.get("sessions", {})
        if not isinstance(sessions, Mapping):
            raise ValueError("state checkpoint must contain a sessions mapping")
        self._data = defaultdict(
            dict,
            {str(key): copy.deepcopy(dict(value)) for key, value in sessions.items()},
        )

    def __repr__(self) -> str:
        return f"InMemoryStateStore(sessions={len(self._data)})"


class StatefulMixin:
    """No-op defaults so existing stateless adapters keep working unchanged."""

    def reset(self, session: Optional[SessionId] = None) -> None:
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        return None


__all__ = [
    "DEFAULT_SESSION",
    "InMemoryStateStore",
    "PolicyState",
    "SessionId",
    "StateStore",
    "StatefulMixin",
    "normalize_session",
]
