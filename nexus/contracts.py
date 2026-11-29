"""Declarative contracts for instructions, actions, tasks and goals.

A contract is metadata, not an executor. It describes the I/O boundary, the
capabilities a unit *requires*, the effects it may produce and the termination
guarantees needed before a task can be promoted into a reusable instruction.
Everything here is standard-library only and additive to v0.7.
"""

from __future__ import annotations

import collections.abc as abc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .core.errors import ContractError

Predicate = Callable[[Mapping[str, Any]], bool]


def _matches_type(value: Any, declared: str) -> bool:
    name = str(declared or "any").lower()
    checks = {
        "any": lambda item: True,
        "str": lambda item: isinstance(item, str),
        "string": lambda item: isinstance(item, str),
        "int": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "float": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "bool": lambda item: isinstance(item, bool),
        "list": lambda item: isinstance(item, list),
        "tuple": lambda item: isinstance(item, tuple),
        "sequence": lambda item: isinstance(item, abc.Sequence) and not isinstance(item, (str, bytes)),
        "dict": lambda item: isinstance(item, dict),
        "mapping": lambda item: isinstance(item, abc.Mapping),
        "callable": lambda item: callable(item),
        "none": lambda item: item is None,
    }
    check = checks.get(name)
    if check is None:
        return True  # Unknown domain-specific type names are documentation only.
    return bool(check(value))


@dataclass(frozen=True)
class FieldSpec:
    """One named field of an input or output contract."""

    name: str
    type: str = "any"
    required: bool = True
    default: Any = None
    description: str = ""

    def validate(self, value: Any) -> Any:
        if value is None:
            if self.required:
                raise ContractError(
                    f"required field {self.name!r} is missing",
                    stage="contract",
                    details={"field": self.name, "type": self.type},
                )
            return self.default
        if not _matches_type(value, self.type):
            raise ContractError(
                f"field {self.name!r} expected {self.type}, got {type(value).__name__}",
                stage="contract",
                details={"field": self.name, "expected": self.type},
            )
        return value

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "default": self.default,
            "description": self.description,
        }


def _as_specs(value: Any) -> Tuple[FieldSpec, ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        specs = []
        for name, declaration in value.items():
            if isinstance(declaration, FieldSpec):
                specs.append(declaration)
            elif isinstance(declaration, str):
                specs.append(FieldSpec(str(name), type=declaration))
            elif isinstance(declaration, Mapping):
                payload = dict(declaration)
                payload.setdefault("name", str(name))
                specs.append(FieldSpec(**payload))
            else:
                specs.append(FieldSpec(str(name), type="any"))
        return tuple(specs)
    return tuple(value)


@dataclass(frozen=True)
class Effect:
    """An externally observable side effect declared by a contract."""

    name: str
    target: str = ""
    idempotency_key: Optional[str] = None
    compensation: Optional[str] = None
    mode: str = "explicit"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "idempotency_key": self.idempotency_key,
            "compensation": self.compensation,
            "mode": self.mode,
        }


@dataclass(frozen=True)
class QoS:
    """Termination, idempotency and checkpoint guarantees of a contract."""

    deadline: Optional[float] = None
    retryable: bool = False
    idempotency: str = "none"
    compensation: Optional[str] = None
    checkpointable: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "deadline": self.deadline,
            "retryable": self.retryable,
            "idempotency": self.idempotency,
            "compensation": self.compensation,
            "checkpointable": self.checkpointable,
        }


@dataclass(frozen=True)
class Contract:
    """Typed I/O boundary plus the guarantees needed for safe composition."""

    name: str
    version: str = "1"
    inputs: Tuple[FieldSpec, ...] = ()
    outputs: Tuple[FieldSpec, ...] = ()
    preconditions: Tuple[str, ...] = ()
    postconditions: Tuple[str, ...] = ()
    capabilities: Tuple[str, ...] = ()
    effects: Tuple[Effect, ...] = ()
    qos: QoS = field(default_factory=QoS)
    terminates: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", _as_specs(self.inputs))
        object.__setattr__(self, "outputs", _as_specs(self.outputs))
        object.__setattr__(self, "preconditions", tuple(self.preconditions or ()))
        object.__setattr__(self, "postconditions", tuple(self.postconditions or ()))
        object.__setattr__(self, "capabilities", tuple(self.capabilities or ()))
        object.__setattr__(self, "effects", tuple(self.effects or ()))

    @property
    def identity(self) -> str:
        return f"{self.name}@{self.version}"

    def _validate_fields(self, fields: Tuple[FieldSpec, ...], value: Any, kind: str) -> Any:
        if not fields:
            return value
        if isinstance(value, Mapping):
            data = dict(value)
        elif len(fields) == 1 and fields[0].name == "value":
            data = {"value": value}
        else:
            raise ContractError(
                f"{kind} of {self.identity!r} must be a mapping",
                stage="contract",
                details={"identity": self.identity},
            )
        checked = dict(data)
        for spec in fields:
            raw = checked[spec.name] if spec.name in checked else None
            checked[spec.name] = spec.validate(raw)
        return checked

    def validate_input(self, value: Any) -> Any:
        return self._validate_fields(self.inputs, value, "input")

    def validate_output(self, value: Any) -> Any:
        return self._validate_fields(self.outputs, value, "output")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "identity": self.identity,
            "inputs": [spec.to_dict() for spec in self.inputs],
            "outputs": [spec.to_dict() for spec in self.outputs],
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "capabilities": list(self.capabilities),
            "effects": [effect.to_dict() for effect in self.effects],
            "qos": self.qos.to_dict(),
            "terminates": self.terminates,
            "description": self.description,
        }


def always_success(results: Mapping[str, Any]) -> bool:
    """Default success predicate: no explicit failure flag in the result map."""

    return not bool(results.get("failed", False))


__all__ = [
    "Contract",
    "ContractError",
    "Effect",
    "FieldSpec",
    "Predicate",
    "QoS",
    "always_success",
]
