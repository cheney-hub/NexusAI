"""Atomic, migratable JSON checkpoints for resumable runs.

The v0.5/v0.6 checkpoints are plain JSON files. This module keeps that format
readable while adding atomic writes, optional gzip, and a migration registry
for future format evolution. No third-party dependency is required.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple

from .core.errors import CheckpointError

CHECKPOINT_VERSION = "nexus-checkpoint-v1"
_MIGRATIONS: Dict[Tuple[str, str], Callable[[Dict[str, Any]], Dict[str, Any]]] = {}


@dataclass
class Checkpoint:
    """A validated checkpoint envelope."""

    data: Dict[str, Any]
    version: str = CHECKPOINT_VERSION

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> "Checkpoint":
        if not isinstance(data, Mapping):
            raise CheckpointError("checkpoint data must be a mapping")
        return cls(data=dict(data), version=str(data.get("checkpoint_version", CHECKPOINT_VERSION)))

    def to_dict(self) -> Dict[str, Any]:
        result = dict(self.data)
        result.setdefault("checkpoint_version", self.version)
        return result

    @property
    def format(self) -> Optional[str]:
        value = self.data.get("format")
        return None if value is None else str(value)


class CheckpointStore(Protocol):
    def save(self, path: str | Path, data: Mapping[str, Any]) -> Path:
        ...

    def load(self, path: str | Path) -> Dict[str, Any]:
        ...


class JsonCheckpointStore:
    """Atomic JSON store; paths ending in ``.gz`` are gzip-compressed."""

    def save(self, path: str | Path, data: Mapping[str, Any]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = Checkpoint.from_data(data).to_dict()
        temporary: Optional[Path] = None
        compressed_file = destination.suffix == ".gz"
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb" if compressed_file else "wt",
                encoding=None if compressed_file else "utf-8",
                dir=str(destination.parent),
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                if compressed_file:
                    with gzip.open(handle, "wt", encoding="utf-8") as compressed:
                        json.dump(payload, compressed, ensure_ascii=False, indent=2)
                else:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary), str(destination))
            temporary = None
        except OSError as exc:
            raise CheckpointError(f"cannot write checkpoint {destination}: {exc}") from exc
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink(missing_ok=True)
        return destination

    def load(self, path: str | Path) -> Dict[str, Any]:
        source = Path(path)
        try:
            if source.suffix == ".gz":
                with gzip.open(source, "rt", encoding="utf-8") as handle:
                    data = json.load(handle)
            else:
                with source.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"cannot read checkpoint {source}: {exc}") from exc
        return Checkpoint.from_data(data).to_dict()


default_store = JsonCheckpointStore()


def register_migration(
    format_name: str, version: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]
) -> None:
    """Register a one-step migration for ``(format, version)``."""

    if not callable(fn):
        raise TypeError("migration must be callable")
    _MIGRATIONS[(format_name, version)] = fn


def migrate(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply registered migrations until no further step matches."""

    result = dict(data)
    seen = set()
    while True:
        format_name = str(result.get("format", ""))
        version = str(result.get("format_version", "1"))
        key = (format_name, version)
        if key in seen or key not in _MIGRATIONS:
            return result
        seen.add(key)
        result = dict(_MIGRATIONS[key](result))


def save(path: str | Path, data: Mapping[str, Any]) -> Path:
    return default_store.save(path, data)


def load(path: str | Path) -> Dict[str, Any]:
    return default_store.load(path)


save_checkpoint = save
load_checkpoint = load


__all__ = [
    "CHECKPOINT_VERSION",
    "Checkpoint",
    "CheckpointError",
    "CheckpointStore",
    "JsonCheckpointStore",
    "default_store",
    "load",
    "load_checkpoint",
    "migrate",
    "register_migration",
    "save",
    "save_checkpoint",
]
