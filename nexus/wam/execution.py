"""Explicit chunk execution policy for real-time WAM/VLA control.

The v0.6 primitives (``AsyncPrefetcher`` and ``TemporalEnsembler``) are still
usable. This module adds a policy object that owns the committed prefix, the
single in-flight inference chunk, staleness, queue backpressure and a fused
fallback action. It is stdlib-only and does not change existing call sites.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.errors import DeadlineExceeded, InferenceError
from .chunking import RealtimePolicy
from .prefetch import AsyncPrefetcher

Fallback = Callable[[Mapping[str, Any]], Any]


@dataclass
class ChunkDecision:
    """Result of one :meth:`ChunkExecutionPolicy.step`."""

    action: Any
    source: str
    committed: int
    in_flight: bool
    stale: bool
    fused: bool = False
    fallback: bool = False
    deadline_exceeded: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "committed": self.committed,
            "in_flight": self.in_flight,
            "stale": self.stale,
            "fused": self.fused,
            "fallback": self.fallback,
            "deadline_exceeded": self.deadline_exceeded,
            "details": dict(self.details),
        }


class ChunkExecutionPolicy:
    """Coordinate chunk inference, execution and fallback deterministically.

    At most one inference job is in flight. A new observation submits a job
    only when the committed prefix is exhausted or the current chunk is stale;
    otherwise the existing chunk is reused. If the queue exceeds ``max_queue``
    the policy degrades to ``fallback`` instead of accumulating latency.
    """

    def __init__(
        self,
        infer: Callable[[Any], Iterable[Any]],
        *,
        chunk_size: int = 4,
        max_queue: int = 2,
        stale_after: Optional[float] = 0.5,
        deadline: Optional[float] = None,
        realtime: Optional[RealtimePolicy] = None,
        fallback: Optional[Fallback] = None,
        fusion: Optional[Callable[[Any, Any], Any]] = None,
        prefetcher: Optional[AsyncPrefetcher] = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if max_queue < 1:
            raise ValueError("max_queue must be at least 1")
        self.infer = infer
        self.chunk_size = int(chunk_size)
        self.max_queue = int(max_queue)
        self.stale_after = stale_after
        self.deadline = deadline
        self.realtime = realtime or RealtimePolicy(chunk_size=chunk_size)
        self.fallback = fallback
        self.fusion = fusion
        self.prefetcher = prefetcher or AsyncPrefetcher(infer, enabled=True)
        self._queue: List[Any] = []
        self._committed = 0
        self._submit_time: Optional[float] = None
        self._source = "empty"
        self._last_action: Any = None
        self.stats: Dict[str, int] = {
            "actions": 0,
            "chunk_reuse": 0,
            "new_chunk": 0,
            "fallback": 0,
            "fused": 0,
            "stale": 0,
            "deadline": 0,
        }

    @property
    def committed(self) -> int:
        return self._committed

    def _now(self) -> float:
        return time.monotonic()

    def _is_stale(self, now: float) -> bool:
        if self.stale_after is None or self._submit_time is None:
            return False
        return now - self._submit_time >= self.stale_after

    def _needs_submission(self, now: float) -> bool:
        if self.prefetcher.busy():
            return False
        if not self._queue:
            return True
        return self._is_stale(now)

    def _submit(self, observation: Any, now: float) -> None:
        if self.prefetcher.busy():
            return
        if self._queue and self._is_stale(now):
            self.prefetcher.discard()
            self._queue.clear()
            self._committed = 0
        self.prefetcher.submit(observation, chunk_size=self.chunk_size)
        self._submit_time = now
        self.stats["new_chunk"] += 1
        self._source = "submitted"

    def _take_ready(self, observation: Any, now: float) -> Any:
        if self.prefetcher.done():
            try:
                result = self.prefetcher.result()
            except Exception as exc:
                raise InferenceError(
                    "chunk inference failed", stage="chunk", retryable=True
                ) from exc
            chunk = list(result)
            if not chunk:
                raise InferenceError("chunk inference returned no actions", stage="chunk")
            self.prefetcher.reset()
            self._queue = chunk[: self.chunk_size]
            self._committed = 0
            self._source = "chunk"
            self._submit_time = now
        if not self._queue:
            raise StopIteration("no action chunk available")
        return self._queue.pop(0)

    def _fallback_action(self, observation: Any, reason: str) -> Any:
        self.stats["fallback"] += 1
        self._source = "fallback"
        if self.fallback is not None:
            return self.fallback(observation)
        return self._last_action

    def step(self, observation: Any) -> ChunkDecision:
        """Return one action plus its execution provenance for an observation."""

        now = self._now()
        deadline_exceeded = (
            self.deadline is not None and self._submit_time is not None
            and now - self._submit_time >= self.deadline
        )
        stale = self._is_stale(now)
        if stale:
            self.stats["stale"] += 1
        if deadline_exceeded:
            self.stats["deadline"] += 1

        # Consume completed work before considering a new submission; otherwise
        # an unconsumed future would block the next chunk.
        ready_action: Any = None
        if self.prefetcher.done():
            ready_action = self._take_ready(observation, now)
        elif self._needs_submission(now):
            self._submit(observation, now)

        in_flight = self.prefetcher.busy()
        fused = False
        try:
            if in_flight and (deadline_exceeded or not self._queue):
                action = self._fallback_action(observation, "in-flight")
                return ChunkDecision(
                    action=action,
                    source=self._source,
                    committed=self._committed,
                    in_flight=True,
                    stale=stale,
                    fallback=True,
                    deadline_exceeded=deadline_exceeded,
                )
            if ready_action is not None:
                action = ready_action
                source = "chunk"
            elif self._queue:
                action = self._queue.pop(0)
                source = "chunk"
            else:
                action = self._take_ready(observation, now)
                source = "chunk"
        except (StopIteration, InferenceError):
            action = self._fallback_action(observation, "unavailable")
            source = self._source
            return ChunkDecision(
                action=action,
                source=source,
                committed=self._committed,
                in_flight=in_flight,
                stale=stale,
                fallback=True,
                deadline_exceeded=deadline_exceeded,
            )

        self.realtime.observe(observation)
        if self.realtime.should_fuse(self._committed):
            fused = True
            self.stats["fused"] += 1
            action = self.realtime.fuse(action, self.realtime.predict())
        else:
            self.stats["chunk_reuse"] += 1
        self._committed += 1
        self._last_action = action
        self.stats["actions"] += 1
        return ChunkDecision(
            action=action,
            source=source,
            committed=self._committed,
            in_flight=in_flight,
            stale=stale,
            fused=fused,
            deadline_exceeded=deadline_exceeded,
        )

    def reset(self) -> None:
        """Drop queued and in-flight work; next step starts with a fresh chunk."""

        self.prefetcher.reset()
        self._queue.clear()
        self._committed = 0
        self._submit_time = None
        self._source = "empty"

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "nexus-chunk-policy-v1",
            "committed": self._committed,
            "queue": list(self._queue),
            "source": self._source,
            "submit_time": self._submit_time,
            "stats": dict(self.stats),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != "nexus-chunk-policy-v1":
            raise ValueError("unsupported chunk policy checkpoint")
        self._committed = int(state.get("committed", 0))
        self._queue = list(state.get("queue", []))
        self._source = str(state.get("source", "chunk"))
        self._submit_time = state.get("submit_time")
        saved = state.get("stats", {})
        for key in self.stats:
            self.stats[key] = int(saved.get(key, 0))


__all__ = ["ChunkDecision", "ChunkExecutionPolicy"]
