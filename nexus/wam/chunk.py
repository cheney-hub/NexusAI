"""Canonical chunking, prefetch and single state-machine chunk policy."""
from __future__ import annotations
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from ..core.errors import InferenceError
from .base import WAMPrediction, _is_number, actions_as_list

class AsyncPrefetcher:
    """One in-flight inference job; no queue, replacement or cancellation API."""
    def __init__(self, infer: Optional[Callable[..., Any]] = None, *, workers: int = 1) -> None:
        if workers != 1:
            raise ValueError("AsyncPrefetcher is single-worker; workers must be 1")
        self.infer = infer if callable(infer) else None
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future: Optional[Future] = None
        self._counted: Optional[Future] = None
        self._submissions = self._completed = self._taken = self._discarded = 0
    @property
    def pending(self) -> bool:
        return self._future is not None and not self._future.done()
    def busy(self) -> bool:
        return self.pending
    def done(self) -> bool:
        return self._future is not None and self._future.done()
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
    def submit(self, *args: Any, **kwargs: Any) -> None:
        if self.pending:
            raise RuntimeError("a prefetch is already in flight")
        if self.done():
            raise RuntimeError("a completed prefetch is unconsumed; use take() or discard() first")
        if args and callable(args[0]) and self.infer is None:
            fn, rest = args[0], args[1:]
            job: Callable[[], Any] = lambda: fn(*rest, **kwargs)
        else:
            if self.infer is None:
                raise RuntimeError("no inference callable configured for this prefetcher")
            options = dict(kwargs)
            payload = args[0] if args else options.pop("observation", None)
            size = options.pop("chunk_size", None)
            infer = self.infer
            def job() -> Any:
                value = infer(payload, **options)
                return list(value)[: int(size)] if size is not None else value
        self._submissions += 1
        self._future = self._pool.submit(job)
    def result(self, timeout: Optional[float] = None) -> Any:
        future = self._future
        if future is None:
            raise RuntimeError("no prefetch has been submitted")
        try:
            value = future.result(timeout=timeout)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError("prefetched inference failed", retryable=True) from exc
        # ``result()`` may be called before ``take()``; count each completed
        # job once so ``stats()["completed"]`` still matches submissions.
        if future is not self._counted:
            self._completed += 1
            self._counted = future
        return value
    def take(self, timeout: Optional[float] = None) -> Any:
        value = self.result(timeout=timeout)
        self._future = None
        self._taken += 1
        return value
    def discard(self) -> bool:
        if self._future is None:
            return False
        self._future.cancel()
        self._future = None
        self._discarded += 1
        return True
    def reset(self) -> None:
        self.discard()
    def stats(self) -> Dict[str, int]:
        return {"submitted": self._submissions, "completed": self._completed,
                "consumed": self._taken, "discarded": self._discarded}
    def close(self, wait: bool = True) -> None:
        self.discard()
        self._pool.shutdown(wait=wait)
    def __enter__(self) -> "AsyncPrefetcher":
        return self
    def __exit__(self, *exc: Any) -> None:
        self.close()
@dataclass
class _Chunk:
    actions: List[Any]
    start: int
    order: int
    @property
    def end(self) -> int:
        return self.start + len(self.actions)

class TemporalEnsembler:
    """Blend overlapping chunks; newer chunks and nearer ticks weigh more."""
    def __init__(self, decay: float = 0.5) -> None:
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        self.decay, self.time = float(decay), 0
        self._chunks: List[_Chunk] = []
        self._sequence = self._generation = 0
    def __len__(self) -> int:
        return self.coverage()
    def __bool__(self) -> bool:
        return self.coverage() > 0
    @property
    def generation(self) -> int:
        return self._generation
    def add(self, actions: Any, *, start: Optional[int] = None) -> None:
        self._add_actions(actions_as_list(actions), start=start)
    def _add_actions(self, actions: List[Any], *, start: Optional[int] = None) -> None:
        if not actions:
            return
        self._chunks.append(_Chunk(list(actions), self.time if start is None else int(start), self._sequence))
        self._sequence += 1
        self._generation += 1
        self._prune()
    def pending(self) -> int:
        return max((chunk.end - self.time for chunk in self._chunks), default=0)
    def coverage(self) -> int:
        if not self._active():
            return 0
        tick = self.time
        while any(chunk.start <= tick < chunk.end for chunk in self._chunks):
            tick += 1
        return tick - self.time
    def has_gap(self) -> bool:
        return self.pending() > 0 and not self._active()
    def _active(self) -> List[Tuple[_Chunk, int]]:
        return [(c, self.time - c.start) for c in self._chunks if c.start <= self.time < c.end]
    def _candidates(self) -> List[Tuple[Any, float]]:
        return [(c.actions[p], self.decay ** p / (1.0 + self._sequence - 1 - c.order))
                for c, p in self._active()]
    def reset(self) -> None:
        self.time = 0
        self._chunks.clear()
        self._sequence = 0
        self._generation += 1
    def _prune(self) -> None:
        self._chunks = [c for c in self._chunks if c.end > self.time]
    def next(self) -> Any:
        candidates = self._candidates()
        if not candidates:
            raise StopIteration("no active action chunk; add() a chunk first")
        value = self._blend(candidates)
        self.time += 1
        self._prune()
        return value
    def try_next(self) -> Optional[Any]:
        return self.next() if self._candidates() else None
    def next_batch(self, size: int) -> List[Any]:
        if size < 1:
            raise ValueError("size must be at least 1")
        values: List[Any] = []
        for _ in range(size):
            value = self.try_next()
            if value is None:
                break
            values.append(value)
        return values
    @staticmethod
    def _blend(candidates: Sequence[Tuple[Any, float]]) -> Any:
        total = sum(weight for _, weight in candidates)
        if total <= 0:
            return candidates[0][0]
        if all(_is_number(action) for action, _ in candidates):
            return sum(action * weight for action, weight in candidates) / total
        vectors: List[List[float]] = []
        for action, _ in candidates:
            values = list(action)
            if (isinstance(action, (str, bytes)) or not isinstance(action, Sequence)
                    or not values or not all(_is_number(v) for v in values)):
                break
            vectors.append(values)
        if len(vectors) == len(candidates) and all(len(v) == len(vectors[0]) for v in vectors):
            return [sum(v[i] * w for v, (_, w) in zip(vectors, candidates)) / total
                    for i in range(len(vectors[0]))]
        return max(candidates, key=lambda c: c[1])[0]
    def snapshot(self) -> Dict[str, Any]:
        return {"time": self.time, "active_chunks": len(self._active()),
                "pending": self.pending(), "coverage": self.coverage(),
                "generation": self._generation, "decay": self.decay}
    def state_dict(self) -> Dict[str, Any]:
        return {"format": "nexus-temporal-ensembler-v1", "time": self.time,
                "sequence": self._sequence, "generation": self._generation,
                "chunks": [{"actions": list(c.actions), "start": c.start, "order": c.order}
                           for c in self._chunks]}
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("temporal ensembler checkpoint must be a mapping")
        if state.get("format") != "nexus-temporal-ensembler-v1":
            raise ValueError("unsupported temporal ensembler checkpoint")
        raw_chunks = state.get("chunks", [])
        if not isinstance(raw_chunks, (list, tuple)):
            raise ValueError("temporal ensembler chunks must be a sequence")
        chunks: List[_Chunk] = []
        for item in raw_chunks:
            if not isinstance(item, Mapping):
                raise ValueError("temporal ensembler chunk must be a mapping")
            try:
                actions = list(item["actions"])
                chunks.append(_Chunk(actions, int(item["start"]), int(item["order"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("malformed temporal ensembler chunk: %s" % exc) from exc
        self.time = int(state.get("time", 0))
        self._sequence = int(state.get("sequence", 0))
        self._generation = int(state.get("generation", 0))
        self._chunks = chunks
        self._prune()
@dataclass
class ChunkDecision:
    action: Any
    source: str
    committed: int
    in_flight: bool
    stale: bool
    fused: bool = False
    fallback: bool = False
    details: Dict[str, Any] = field(default_factory=dict)
    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "committed": self.committed, "in_flight": self.in_flight,
                "stale": self.stale, "fused": self.fused, "fallback": self.fallback,
                "details": dict(self.details)}
def _as_actions(value: Any) -> List[Any]:
    """Flat numeric vectors are scalar-action chunks in the control loop."""
    if isinstance(value, WAMPrediction):
        return list(value.actions)
    if isinstance(value, Mapping):
        return _as_actions(value.get("actions", value.get("action")))
    if isinstance(value, (list, tuple)) and all(_is_number(v) for v in value):
        return list(value)
    return actions_as_list(value)

class ChunkPolicy:
    """One state machine for chunk inference, execution and fallback."""
    def __init__(self, infer: Optional[Callable[[Any], Any]] = None, *, prefetch: bool = True,
                 decay: float = 0.5, chunk_size: int = 4,
                 stale_after: Optional[float] = None,
                 fallback: Optional[Callable[[Any], Any]] = None,
                 prefetcher: Optional[AsyncPrefetcher] = None) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        self.infer, self.chunk_size = infer, int(chunk_size)
        self.stale_after, self.fallback = stale_after, fallback
        self.ensemble = TemporalEnsembler(decay=decay)
        self.prefetcher = prefetcher if prefetcher is not None else (
            AsyncPrefetcher(infer) if prefetch and infer is not None else None)
        self._committed, self._submit_time = 0, None
        self._source, self._last_action, self._last_observation = "empty", None, None
        self.stats = {k: 0 for k in ("actions", "sync", "prefetched", "fallback",
                                     "chunk_reuse", "new_chunk", "stale")}
    @property
    def committed(self) -> int:
        return self._committed
    def _is_stale(self, now: float) -> bool:
        return (self.stale_after is not None and self._submit_time is not None
                and now - self._submit_time >= self.stale_after)
    def _predict(self, observation: Any, **kwargs: Any) -> Any:
        return self.infer(observation, **kwargs) if self.infer is not None else None
    def observe(self, observation: Any) -> None:
        self._last_observation = observation
    def predict(self, observation: Any = None, **kwargs: Any) -> Any:
        target = self._last_observation if observation is None else observation
        if target is None:
            return None
        self._last_observation = target
        return self._predict(target, **kwargs)
    def prefetch(self, observation: Any, **kwargs: Any) -> None:
        if self.prefetcher is None:
            raise RuntimeError("ChunkPolicy was created without prefetch support")
        if self.prefetcher.busy():
            raise RuntimeError("a prefetch is already in flight")
        # An explicit prefetch supersedes an unconsumed result; otherwise
        # submit() would reject the new observation after a chunk finished.
        if self.prefetcher.done():
            self.prefetcher.discard()
        self._last_observation = observation
        self._submit_time = time.monotonic()
        self.prefetcher.submit(observation, chunk_size=self.chunk_size, **kwargs)
        self._source = "submitted"
        self.stats["new_chunk"] += 1
    def _needs_submission(self, now: float) -> bool:
        return self.prefetcher is not None and not self.prefetcher.busy()
    def _submit(self, observation: Any, now: float, **kwargs: Any) -> None:
        if self.prefetcher is None or self.prefetcher.busy():
            return
        self.prefetcher.submit(observation, chunk_size=self.chunk_size, **kwargs)
        self._submit_time, self._source = now, "submitted"
        self.stats["new_chunk"] += 1
    def _take_chunk(self, now: float) -> List[Any]:
        chunk = _as_actions(self.prefetcher.take(timeout=0))
        if not chunk:
            raise InferenceError("chunk inference returned no actions", stage="chunk")
        self.stats["prefetched"] += 1
        self._submit_time, self._source = now, "chunk"
        return chunk[: self.chunk_size]
    def _sync_chunk(self, observation: Any, **kwargs: Any) -> List[Any]:
        try:
            chunk = _as_actions(self._predict(observation, **kwargs))
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError("inference failed", stage="chunk") from exc
        if not chunk:
            raise InferenceError("inference returned no actions", stage="chunk")
        self.stats["sync"] += 1
        self._source = "sync"
        return chunk[: self.chunk_size]
    def _fallback(self, observation: Any) -> Any:
        self.stats["fallback"] += 1
        self._source = "fallback"
        return self.fallback(observation) if self.fallback is not None else self._last_action
    def _commit(self, action: Any) -> ChunkDecision:
        self._committed += 1
        self.stats["actions"] += 1
        self._last_action = action
        return ChunkDecision(action, self._source, self._committed,
                             bool(self.prefetcher is not None and self.prefetcher.busy()), False)
    def step(self, observation: Any = None, **kwargs: Any) -> ChunkDecision:
        observation = self._last_observation if observation is None else observation
        now = time.monotonic()
        stale = self._is_stale(now)
        if stale:
            self.stats["stale"] += 1
        action = self.ensemble.try_next()
        if action is not None:
            self.stats["chunk_reuse"] += 1
            decision = self._commit(action)
            decision.stale = stale
        else:
            if self.prefetcher is not None and self.prefetcher.done():
                try:
                    self.ensemble._add_actions(self._take_chunk(now))
                    action = self.ensemble.next()
                except (InferenceError, StopIteration) as exc:
                    if isinstance(exc, InferenceError) and self.prefetcher is not None:
                        self.prefetcher.discard()
                    action = None
            elif self._needs_submission(now):
                self._submit(observation, now, **kwargs)
            if action is None:
                in_flight = bool(self.prefetcher is not None and self.prefetcher.busy())
                if in_flight:
                    return ChunkDecision(self._fallback(observation), self._source,
                                         self._committed, True, stale, fallback=True)
                try:
                    self.ensemble._add_actions(self._sync_chunk(observation, **kwargs))
                    action = self.ensemble.next()
                except (InferenceError, StopIteration):
                    return ChunkDecision(self._fallback(observation), self._source,
                                         self._committed, False, stale, fallback=True)
            decision = self._commit(action)
            decision.stale = stale
        self._last_observation = observation
        return decision
    def act(self, observation: Any = None, **kwargs: Any) -> Any:
        return self.step(observation, **kwargs).action
    def reset(self) -> None:
        self.ensemble.reset()
        if self.prefetcher is not None:
            self.prefetcher.discard()
        self._committed, self._submit_time, self._source = 0, None, "empty"
        self._last_action, self._last_observation = None, None
    def close(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.close()
    def __enter__(self) -> "ChunkPolicy":
        return self
    def __exit__(self, *exc: Any) -> None:
        self.close()

class RealtimePolicy(ChunkPolicy):
    """Compatibility wrapper with model-first construction."""
    def __init__(self, model: Any = None, *, prefetch: bool = True, decay: float = 0.5,
                 workers: int = 1, chunk_size: Optional[int] = None,
                 infer: Optional[Callable[[Any], Any]] = None,
                 stale_after: Optional[float] = None,
                 fallback: Optional[Callable[[Any], Any]] = None) -> None:
        if workers != 1:
            raise ValueError("RealtimePolicy is single-worker; workers must be 1")
        if infer is None and model is not None:
            def infer(observation: Any, **kwargs: Any) -> Any:
                value = (model.predict(observation, **kwargs) if hasattr(model, "predict")
                         else model.infer(observation, **kwargs))
                return _as_actions(value)
        super().__init__(infer, prefetch=prefetch, decay=decay,
                         chunk_size=4 if chunk_size is None else chunk_size,
                         stale_after=stale_after, fallback=fallback)

ChunkExecutionPolicy = ChunkPolicy

__all__ = ("AsyncPrefetcher ChunkDecision ChunkExecutionPolicy ChunkPolicy "
           "RealtimePolicy TemporalEnsembler").split()
