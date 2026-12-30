"""Atomic, migratable JSON checkpoints for resumable runs."""
from __future__ import annotations
import gzip
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple

from .core.errors import CheckpointError

CHECKPOINT_VERSION = "nexus-checkpoint-v1"
_MIGRATIONS: Dict[Tuple[str, str], Callable[[Dict[str, Any]], Dict[str, Any]]] = {}


def _fsync_directory(path: Path) -> None:
    """Best-effort directory fsync; not all platforms/filesystems support it."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        # Windows and some network filesystems may not support directory fsync.
        return
    finally:
        os.close(fd)


def _replace_with_retry(source: Path, destination: Path, *,
                        attempts: int = 5, delay: float = 0.02) -> None:
    """Replace ``destination`` atomically, retrying transient Windows locks.

    Antivirus scanners and search indexers can briefly hold the destination
    file open on Windows, making ``os.replace`` fail with ``PermissionError``.
    The temporary file is unique per writer, so retrying is safe.
    """
    for attempt in range(attempts):
        try:
            os.replace(str(source), str(destination))
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(delay * (attempt + 1))


@dataclass
class Checkpoint:
    """A validated checkpoint envelope."""

    data: Dict[str, Any]
    version: str = CHECKPOINT_VERSION

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> "Checkpoint":
        if not isinstance(data, Mapping):
            raise CheckpointError("checkpoint data must be a mapping")
        return cls(dict(data), str(data.get("checkpoint_version", CHECKPOINT_VERSION)))

    def to_dict(self) -> Dict[str, Any]:
        result = dict(self.data); result.setdefault("checkpoint_version", self.version); return result

    @property
    def format(self) -> Optional[str]:
        value = self.data.get("format"); return None if value is None else str(value)


class CheckpointStore(Protocol):
    def save(self, path: Any, data: Mapping[str, Any]) -> Any: ...
    def load(self, path: Any) -> Dict[str, Any]: ...


class JsonCheckpointStore:
    """Atomic JSON store; paths ending in ``.gz`` are gzip-compressed."""

    def save(self, path: Any, data: Mapping[str, Any]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = checkpoint_envelope(data)
        temporary: Optional[Path] = None
        compressed = destination.suffix == ".gz"
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb" if compressed else "wt",
                encoding=None if compressed else "utf-8",
                dir=str(destination.parent),
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                if compressed:
                    with gzip.open(handle, "wt", encoding="utf-8") as stream:
                        json.dump(payload, stream, ensure_ascii=False, indent=2)
                        stream.flush()
                else:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                    handle.flush()
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(temporary, destination)
            _fsync_directory(destination.parent)
            temporary = None
        except (OSError, TypeError, ValueError) as exc:
            raise CheckpointError("cannot write checkpoint %s: %s" % (destination, exc)) from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return destination

    def load(self, path: Any) -> Dict[str, Any]:
        source = Path(path)
        try:
            opener = gzip.open if source.suffix == ".gz" else open
            with opener(source, "rt", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise CheckpointError("cannot read checkpoint %s: %s" % (source, exc)) from exc
        if not isinstance(data, Mapping):
            raise CheckpointError(
                "checkpoint %s must contain a JSON object, got %s"
                % (source, type(data).__name__))
        return checkpoint_envelope(migrate(data))


default_store = JsonCheckpointStore()


def checkpoint_envelope(data: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, Mapping):
        raise CheckpointError(
            "checkpoint data must be a mapping, got %s" % type(data).__name__)
    result = dict(data); result.setdefault("checkpoint_version", CHECKPOINT_VERSION); return result


def save_payload(path: Any, payload: Mapping[str, Any], store: Optional[CheckpointStore] = None) -> Any:
    return (store or default_store).save(path, checkpoint_envelope(payload))


def load_payload(path: Any, store: Optional[CheckpointStore] = None) -> Dict[str, Any]:
    return (store or default_store).load(path)


def register_migration(format_name: str, version: str,
                       fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
    if not callable(fn):
        raise TypeError("migration must be callable")
    _MIGRATIONS[(format_name, version)] = fn


def migrate(data: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, Mapping):
        raise CheckpointError(
            "checkpoint data must be a mapping, got %s" % type(data).__name__)
    result = dict(data)
    seen = set()
    while True:
        key = (str(result.get("format", "")), str(result.get("format_version", "1")))
        if key in seen or key not in _MIGRATIONS:
            return result
        seen.add(key)
        migrated = _MIGRATIONS[key](result)
        if not isinstance(migrated, Mapping):
            raise CheckpointError(
                "migration for %s/%s returned %s, expected a mapping"
                % (key[0], key[1], type(migrated).__name__))
        result = dict(migrated)


def save(path: Any, data: Mapping[str, Any]) -> Any: return default_store.save(path, data)
def load(path: Any) -> Dict[str, Any]: return default_store.load(path)
save_checkpoint = save
load_checkpoint = load

__all__ = ["CHECKPOINT_VERSION", "Checkpoint", "CheckpointError", "CheckpointStore", "JsonCheckpointStore", "checkpoint_envelope", "default_store", "load", "load_checkpoint", "load_payload", "migrate", "register_migration", "save", "save_checkpoint", "save_payload"]
