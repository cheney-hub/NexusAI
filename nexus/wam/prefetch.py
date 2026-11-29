"""Tiny stdlib-only async prefetch helper for slow model calls."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, Mapping, Optional

from ..core.errors import InferenceError


class AsyncPrefetcher:
    """Run one inference call in a worker thread while the robot acts.

    Only one call may be in flight. A completed result stays available until
    :meth:`take` consumes it, which makes the timing of real-time chunking
    explicit instead of hiding it behind callbacks. A completed-but-unconsumed
    result is never overwritten silently: callers must consume it, discard it,
    or pass ``replace=True`` when submitting new work.
    """

    def __init__(
        self,
        workers: int = 1,
        *,
        infer: Optional[Callable[..., Any]] = None,
        enabled: bool = True,
    ) -> None:
        # ``AsyncPrefetcher(infer, enabled=True)`` is accepted as a convenience
        # for the execution-policy API while ``AsyncPrefetcher(workers=2)``
        # remains the v0.6 form.
        if callable(workers):
            infer = workers
            workers = 1
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._future: Optional[Future] = None
        self.infer = infer
        self.enabled = bool(enabled)
        self._submissions = 0
        self._completed = 0
        self._taken = 0
        self._discarded = 0
        self._failed = 0
        self._last_error: Optional[BaseException] = None
        self._last_error_text: Optional[str] = None

    @property
    def pending(self) -> bool:
        """Whether inference is actively running."""

        return self._future is not None and not self._future.done()

    def busy(self) -> bool:
        return self.pending

    def done(self) -> bool:
        """Whether a completed result is waiting to be consumed."""

        return self._future is not None and self._future.done()

    ready = done

    @property
    def queue(self) -> int:
        return 1 if self._future is not None else 0

    @property
    def failed(self) -> bool:
        return self._future is not None and self._future.done() and self.exception() is not None

    @property
    def submitted(self) -> int:
        return self._submissions

    @property
    def completed(self) -> int:
        return self._completed

    @property
    def consumed(self) -> int:
        return self._taken

    @property
    def discarded(self) -> int:
        return self._discarded

    def submit(self, *args: Any, replace: bool = False, **kwargs: Any) -> None:
        """Start inference in the background.

        Two forms are supported:

        * ``submit(fn, *args, **kwargs)`` runs ``fn`` (v0.6 compatible).
        * ``submit(payload, chunk_size=n)`` runs the configured ``infer`` and
          optionally slices its output to ``n`` actions.
        """

        if not self.enabled:
            raise RuntimeError("prefetch is disabled")
        if self.pending:
            raise RuntimeError("a prefetch is already in flight")
        if self.done():
            if not replace:
                raise RuntimeError(
                    "a completed prefetch is unconsumed; use take()/discard() or replace=True"
                )
            # Consume the old result if it succeeded so exceptions are not
            # silently swallowed; a failed result is intentionally discarded.
            if not self.failed:
                try:
                    self._future.result(timeout=0)  # noqa: F841 - validation only
                except Exception:
                    pass
            self._discarded += 1
            self._future = None

        if args and callable(args[0]) and self.infer is None:
            fn, rest = args[0], args[1:]
            job: Callable[[], Any] = lambda: fn(*rest, **kwargs)
        else:
            if self.infer is None:
                raise RuntimeError("no inference callable configured for this prefetcher")
            payload = args[0] if args else kwargs.pop("observation", None)
            chunk_size = kwargs.pop("chunk_size", None)
            infer = self.infer

            def job() -> Any:
                result = infer(payload)
                if chunk_size is not None:
                    result = list(result)[: int(chunk_size)]
                return result

        self._submissions += 1
        self._future = self._pool.submit(job)

    def result(self, timeout: Optional[float] = None) -> Any:
        """Return the completed value without clearing it."""

        if self._future is None:
            raise RuntimeError("no prefetch has been submitted")
        try:
            value = self._future.result(timeout=timeout)
        except Exception as exc:
            self._failed += 1
            self._last_error = exc
            self._last_error_text = str(exc)
            if isinstance(exc, InferenceError):
                raise
            raise InferenceError("prefetched inference failed", retryable=True) from exc
        self._completed += 1
        return value

    def exception(self) -> Optional[BaseException]:
        if self._future is None or not self._future.done():
            return None
        return self._future.exception()

    def error(self) -> Optional[BaseException]:
        """Return the first observed failure, including already-consumed ones."""

        return self._last_error

    def take(self, timeout: Optional[float] = None) -> Any:
        """Return and clear the completed value."""

        value = self.result(timeout=timeout)
        self._future = None
        self._taken += 1
        return value

    def replace(self, *args: Any, **kwargs: Any) -> None:
        """Discard any current work and submit new work."""

        self.discard()
        self.submit(*args, replace=True, **kwargs)

    def discard(self) -> bool:
        """Drop current work; return whether something was pending or completed."""

        if self._future is None:
            return False
        self._future.cancel()
        self._future = None
        self._discarded += 1
        return True

    def cancel(self) -> bool:
        if self._future is None:
            return False
        cancelled = self._future.cancel()
        if cancelled:
            self._future = None
            self._discarded += 1
        return cancelled

    def reset(self) -> None:
        self.discard()
        self._last_error = None
        self._last_error_text = None

    def stats(self) -> Dict[str, int]:
        return {
            "submitted": self._submissions,
            "completed": self._completed,
            "consumed": self._taken,
            "discarded": self._discarded,
            "failed": self._failed,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore counters only; live threads cannot be restored from JSON."""

        self.reset()
        counters = state.get("counters", state)
        for key in ("submitted", "completed", "consumed", "discarded", "failed"):
            setattr(self, "_" + key, int(counters.get(key, 0)))

    def state_dict(self) -> Dict[str, Any]:
        return {"format": "nexus-prefetch-v1", "counters": self.stats()}

    def close(self, wait: bool = True) -> None:
        self.discard()
        self._pool.shutdown(wait=wait)

    def __enter__(self) -> "AsyncPrefetcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["AsyncPrefetcher"]
