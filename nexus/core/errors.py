"""Exception types that keep failures diagnosable in real pipelines."""


class NexusError(Exception):
    """Base class for all NexusAI errors."""


class GraphValidationError(NexusError, ValueError):
    """Raised when a graph cannot be executed (cycle, missing input, bad node)."""

    # Inherits ValueError so existing callers/tests that catch ValueError keep working.


class NodeExecutionError(NexusError):
    """Raised when a node fails; the original exception is chained as __cause__."""
