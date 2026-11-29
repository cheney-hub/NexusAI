"""Tiny stdlib-only async prefetch helper for slow model calls."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional


class AsyncPrefetcher:
    """Run one inference call in a worker thread while the robot acts.

    Only one call may be in flight. A completed result stays available until
    :meth:`take` consumes it, which makes the timing of real-time chunking
    explicit instead of hiding it behind callbacks.
    """

    def __init__(self, workers: int = 1) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._future: Optional[Future] = None

    @property
    def pending(self) -> bool:
        return self._future is not None and not self._future.done()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Start ``fn(*args, **kwargs)`` in the background."""

        if self.pending:
            raise RuntimeError("a prefetch is already in flight")
        self._future = self._pool.submit(fn, *args, **kwargs)

    def ready(self) -> bool:
        return self._future is not None and self._future.done()

    def result(self, timeout: Optional[float] = None) -> Any:
        """Return the completed value without clearing it."""

        if self._future is None:
            raise RuntimeError("no prefetch has been submitted")
        return self._future.result(timeout=timeout)

    def take(self, timeout: Optional[float] = None) -> Any:
        """Return and clear the completed value."""

        value = self.result(timeout=timeout)
        self._future = None
        return value

    def cancel(self) -> bool:
        if self._future is None:
            return False
        cancelled = self._future.cancel()
        if cancelled:
            self._future = None
        return cancelled

    def close(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

    def __enter__(self) -> "AsyncPrefetcher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
