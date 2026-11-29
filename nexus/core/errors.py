"""Exception types that keep failures diagnosable in real pipelines."""

from __future__ import annotations

from typing import Any, Dict, Optional


class NexusError(Exception):
    """Base class for all NexusAI errors."""

    def to_dict(self) -> Dict[str, Any]:
        """Return a serialisable error envelope for logs and remote runtimes."""

        return {"type": type(self).__name__, "message": str(self)}


class StructuredError(NexusError):
    """Error carrying attribution and retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        node: Optional[str] = None,
        stage: Optional[str] = None,
        worker: Optional[str] = None,
        retryable: bool = False,
        retry_after: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.node = node
        self.stage = stage
        self.worker = worker
        self.retryable = bool(retryable)
        self.retry_after = retry_after
        self.details = dict(details or {})

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        result.update(
            {
                "node": self.node,
                "stage": self.stage,
                "worker": self.worker,
                "retryable": self.retryable,
                "retry_after": self.retry_after,
                "details": dict(self.details),
            }
        )
        return result


class ContractError(StructuredError, ValueError):
    """Raised when a value violates a declared input/output contract."""


class PlanValidationError(StructuredError, ValueError):
    """Raised when a plan cannot be compiled, promoted or safely resumed."""


class GraphValidationError(NexusError, ValueError):
    """Raised when a graph cannot be executed (cycle, missing input, bad node)."""

    # Inherits ValueError so existing callers/tests that catch ValueError keep working.


class NodeExecutionError(NexusError):
    """Raised when a node fails; the original exception is chained as __cause__."""


class CapabilityError(StructuredError, ValueError):
    """Raised when a required adapter/runtime capability is unavailable."""


class InferenceError(StructuredError, RuntimeError):
    """Raised when a backend or prefetched inference call fails."""


class CheckpointError(StructuredError):
    """Raised when a checkpoint cannot be written, read or migrated."""


class RemoteExecutionError(StructuredError):
    """Raised by runtime adapters when a remote node cannot be executed."""


class DeadlineExceeded(StructuredError, TimeoutError):
    """Raised when a call misses its deadline."""


class RetryableError(StructuredError):
    """Marker error for transient backend or worker failures."""
