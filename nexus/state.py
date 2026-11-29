"""Session-scoped state, effect ledger and execution context (stdlib only)."""
from __future__ import annotations
import copy
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple

from .checkpoint import CheckpointStore
from .contracts import Effect

SessionId = str
DEFAULT_SESSION: SessionId = "default"


def normalize_session(session: Optional[SessionId]) -> SessionId: return DEFAULT_SESSION if session is None else str(session)


@dataclass(frozen=True)
class SessionScope:
    path: Tuple[str, ...] = ()
    @classmethod
    def root(cls, name: Any = None) -> "SessionScope": return cls((normalize_session(name),))
    def child(self, name: Any) -> "SessionScope": return SessionScope(self.path + (str(name),))
    def key(self) -> str: return "/".join(self.path) if self.path else DEFAULT_SESSION
    def __str__(self) -> str: return self.key()


class PolicyState(Protocol):
    def reset(self, session: Optional[SessionId] = None) -> None: ...
    def state_dict(self) -> Dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class StateStore(Protocol):
    def get(self, session: Optional[SessionId], key: str, default: Any = None) -> Any: ...
    def set(self, session: Optional[SessionId], key: str, value: Any) -> None: ...
    def clear(self, session: Optional[SessionId] = None) -> None: ...
    def state_dict(self) -> Dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class InMemoryStateStore:
    """Copy-on-read state store keyed by session."""

    def __init__(self) -> None:
        self._data: Dict[str, Dict[str, Any]] = defaultdict(dict)

    def get(self, session: Optional[SessionId], key: str, default: Any = None) -> Any:
        return copy.deepcopy(self._data[normalize_session(session)].get(key, default))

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
        self._data = defaultdict(dict,
                                {str(key): copy.deepcopy(dict(value)) for key, value in sessions.items()})

    def __repr__(self) -> str:
        return "InMemoryStateStore(sessions=%d)" % len(self._data)


class StatefulMixin:
    def reset(self, session: Optional[SessionId] = None) -> None: return None
    def state_dict(self) -> Dict[str, Any]: return {}
    def load_state_dict(self, state: Mapping[str, Any]) -> None: return None


@dataclass(frozen=True)
class EffectRecord:
    name: str
    target: str = ""
    status: str = "committed"
    idempotency_key: Optional[str] = None
    compensation: Optional[str] = None
    attempt: int = 1
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EffectLedger:
    def __init__(self, records: Optional[Any] = None) -> None:
        self.records = [self._coerce(record) for record in (records or [])]

    @staticmethod
    def _coerce(record: Any) -> EffectRecord:
        if isinstance(record, EffectRecord):
            return record
        if isinstance(record, Mapping):
            return EffectRecord(**dict(record))
        raise TypeError("effect record must be an EffectRecord or mapping")

    def record(self, effect: Effect, *, status: str = "committed", attempt: int = 1, details: Optional[Mapping[str, Any]] = None) -> EffectRecord:
        entry = EffectRecord(effect.name, effect.target, status, effect.idempotency_key, effect.compensation, attempt, dict(details or {}))
        self.records.append(entry); return entry

    def observe(self, name: str, *, target: str = "", idempotency_key: Optional[str] = None,
                attempt: int = 1, details: Optional[Mapping[str, Any]] = None) -> EffectRecord:
        return self.record(Effect(name, target=target, idempotency_key=idempotency_key),
                           attempt=attempt, details=details)

    def to_dict(self) -> Dict[str, Any]:
        return {"format": "nexus-effects-v1", "records": [r.to_dict() for r in self.records]}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("effect state must be a mapping")
        self.records = [self._coerce(record) for record in state.get("records", ())]

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)


@dataclass
class ExecutionEnv:
    """Execution metadata passed alongside business input values."""

    session: SessionScope = field(default_factory=lambda: SessionScope.root(DEFAULT_SESSION))
    runtime: Any = None
    state_store: Optional[StateStore] = None
    checkpoint_store: Optional[CheckpointStore] = None
    effects: EffectLedger = field(default_factory=EffectLedger)
    attempt: int = 1
    deadline: Optional[float] = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ExecutionEnv":
        value = data.get("session", DEFAULT_SESSION)
        if isinstance(value, SessionScope):
            session = value
        elif isinstance(value, (tuple, list)):
            session = SessionScope(tuple(str(part) for part in value))
        else:
            session = SessionScope.root(value)
        effects = data.get("effects")
        if not isinstance(effects, EffectLedger):
            effects = EffectLedger(effects.get("records", ()) if isinstance(effects, Mapping) else ())
        return cls(session=session, runtime=data.get("runtime"), state_store=data.get("state"),
                   checkpoint_store=data.get("checkpoint_store"), effects=effects,
                   attempt=int(data.get("attempt", 1)), deadline=data.get("deadline"))

    @classmethod
    def from_ctx(cls, ctx: Mapping[str, Any]) -> "ExecutionEnv":
        env = ctx.get("env") if isinstance(ctx, Mapping) else None
        return env if isinstance(env, ExecutionEnv) else cls.from_mapping(ctx if isinstance(ctx, Mapping) else {})

    def child(self, name: Any, **overrides: Any) -> "ExecutionEnv":
        values = {"session": self.session.child(name), "runtime": self.runtime,
                  "state_store": self.state_store, "checkpoint_store": self.checkpoint_store,
                  "effects": self.effects, "attempt": self.attempt, "deadline": self.deadline}
        overrides.pop("trace", None)  # legacy contexts may still carry these keys
        overrides.pop("parent", None)
        values.update(overrides)
        return ExecutionEnv(**values)

    def with_attempt(self, attempt: int, *, deadline: Optional[float] = None) -> "ExecutionEnv":
        return replace(self, attempt=attempt, deadline=self.deadline if deadline is None else deadline)

    def to_ctx(self) -> Dict[str, Any]:
        return {"env": self, "session": self.session.key(), "state": self.state_store,
                "runtime": self.runtime, "checkpoint_store": self.checkpoint_store,
                "effects": self.effects, "attempt": self.attempt, "deadline": self.deadline}

    def to_dict(self) -> Dict[str, Any]:
        return {"session": self.session.key(), "attempt": self.attempt, "deadline": self.deadline,
                "effects": self.effects.to_dict()}


__all__ = ["DEFAULT_SESSION", "EffectLedger", "EffectRecord", "ExecutionEnv", "InMemoryStateStore", "PolicyState", "SessionId", "SessionScope", "StateStore", "StatefulMixin", "normalize_session"]
