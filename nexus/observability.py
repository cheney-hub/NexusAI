"""Minimal execution context shared by the plan and graph layers.

This is deliberately small in v0.8 P0: hierarchical session scopes, an effect
ledger and an environment object that flows through ``Graph.run(ctx=...)``.
Full span/trace export can be added later without changing the plan API.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Tuple

from .checkpoint import CheckpointStore
from .contracts import Effect
from .state import DEFAULT_SESSION, StateStore, normalize_session


@dataclass(frozen=True)
class SessionScope:
    """Hierarchical session path such as ``robot-a/pick-cup/attempt-2``."""

    path: Tuple[str, ...] = ()

    @classmethod
    def root(cls, name: Any = None) -> "SessionScope":
        return cls((normalize_session(name),))

    def child(self, name: Any) -> "SessionScope":
        return SessionScope(self.path + (str(name),))

    def key(self) -> str:
        return "/".join(self.path) if self.path else DEFAULT_SESSION

    def __str__(self) -> str:
        return self.key()


@dataclass(frozen=True)
class EffectRecord:
    """One observed side effect, used to make retry/resume decisions explicit."""

    name: str
    target: str = ""
    status: str = "committed"
    idempotency_key: Optional[str] = None
    compensation: Optional[str] = None
    attempt: int = 1
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "status": self.status,
            "idempotency_key": self.idempotency_key,
            "compensation": self.compensation,
            "attempt": self.attempt,
            "details": dict(self.details),
        }


class EffectLedger:
    """Append-only in-memory ledger; persisted in task checkpoints."""

    def __init__(self, records: Optional[Any] = None) -> None:
        self.records = [self._coerce(record) for record in (records or [])]

    @staticmethod
    def _coerce(record: Any) -> EffectRecord:
        if isinstance(record, EffectRecord):
            return record
        if isinstance(record, Mapping):
            return EffectRecord(**dict(record))
        raise TypeError("effect record must be an EffectRecord or mapping")

    def record(
        self,
        effect: Effect,
        *,
        status: str = "committed",
        attempt: int = 1,
        details: Optional[Mapping[str, Any]] = None,
    ) -> EffectRecord:
        entry = EffectRecord(
            name=effect.name,
            target=effect.target,
            status=status,
            idempotency_key=effect.idempotency_key,
            compensation=effect.compensation,
            attempt=attempt,
            details=dict(details or {}),
        )
        self.records.append(entry)
        return entry

    def observe(
        self,
        name: str,
        *,
        target: str = "",
        idempotency_key: Optional[str] = None,
        attempt: int = 1,
        details: Optional[Mapping[str, Any]] = None,
    ) -> EffectRecord:
        return self.record(
            Effect(name, target=target, idempotency_key=idempotency_key),
            attempt=attempt,
            details=details,
        )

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
    trace: Dict[str, Any] = field(default_factory=dict)
    effects: EffectLedger = field(default_factory=EffectLedger)
    attempt: int = 1
    deadline: Optional[float] = None
    parent: Optional["ExecutionEnv"] = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ExecutionEnv":
        session_value = data.get("session", DEFAULT_SESSION)
        if isinstance(session_value, SessionScope):
            session = session_value
        elif isinstance(session_value, (tuple, list)):
            session = SessionScope(tuple(str(part) for part in session_value))
        else:
            session = SessionScope.root(session_value)

        effects = data.get("effects")
        if not isinstance(effects, EffectLedger):
            effects = EffectLedger(
                effects.get("records", ()) if isinstance(effects, Mapping) else ()
            )
        trace = data.get("trace")
        return cls(
            session=session,
            runtime=data.get("runtime"),
            state_store=data.get("state"),
            checkpoint_store=data.get("checkpoint_store"),
            trace=dict(trace) if isinstance(trace, Mapping) else {},
            effects=effects,
            attempt=int(data.get("attempt", 1)),
            deadline=data.get("deadline"),
        )

    @classmethod
    def from_ctx(cls, ctx: Mapping[str, Any]) -> "ExecutionEnv":
        env = ctx.get("env") if isinstance(ctx, Mapping) else None
        if isinstance(env, ExecutionEnv):
            return env
        return cls.from_mapping(ctx if isinstance(ctx, Mapping) else {})

    def child(self, name: Any, **overrides: Any) -> "ExecutionEnv":
        values = {
            "session": self.session.child(name),
            "runtime": self.runtime,
            "state_store": self.state_store,
            "checkpoint_store": self.checkpoint_store,
            "trace": dict(self.trace),
            "effects": self.effects,
            "attempt": self.attempt,
            "deadline": self.deadline,
            "parent": self,
        }
        values.update(overrides)
        return ExecutionEnv(**values)

    def with_attempt(self, attempt: int, *, deadline: Optional[float] = None) -> "ExecutionEnv":
        return replace(self, attempt=attempt, deadline=deadline if deadline is not None else self.deadline)

    def to_ctx(self) -> Dict[str, Any]:
        return {
            "env": self,
            "session": self.session.key(),
            "state": self.state_store,
            "runtime": self.runtime,
            "checkpoint_store": self.checkpoint_store,
            "effects": self.effects,
            "trace": self.trace,
            "attempt": self.attempt,
            "deadline": self.deadline,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session": self.session.key(),
            "attempt": self.attempt,
            "deadline": self.deadline,
            "trace": dict(self.trace),
            "effects": self.effects.to_dict(),
        }


__all__ = ["EffectLedger", "EffectRecord", "ExecutionEnv", "SessionScope"]
