"""Action chunking and real-time temporal ensembling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .core import WAMPrediction, _is_number, actions_as_list
from .prefetch import AsyncPrefetcher


@dataclass
class _Chunk:
    actions: List[Any]
    start: int
    order: int

    @property
    def end(self) -> int:
        return self.start + len(self.actions)


class TemporalEnsembler:
    """Blend overlapping action chunks at each control tick.

    Newer chunks receive more weight, and within a chunk the current action
    receives more weight than distant future actions. Numeric vectors are
    averaged element-wise; discrete or opaque actions fall back to the
    highest-weight candidate. This is the small, dependency-free version of
    real-time chunking (RTC).

    ``pending()`` reports the furthest scheduled tick, so a future chunk can
    make it positive while the current tick has a gap. Use :meth:`coverage` or
    :meth:`try_next` when a missing action must not surface as ``StopIteration``.
    """

    def __init__(self, decay: float = 0.5) -> None:
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        self.decay = float(decay)
        self.time = 0
        self._chunks: List[_Chunk] = []
        self._sequence = 0
        self._generation = 0

    def __len__(self) -> int:
        return self.coverage()

    def __bool__(self) -> bool:
        return self.coverage() > 0

    @property
    def generation(self) -> int:
        return self._generation

    def add(self, actions: Any, *, start: Optional[int] = None) -> None:
        """Enqueue a chunk; ``start`` defaults to the current control tick."""

        normalized = actions_as_list(actions)
        if not normalized:
            return
        self._chunks.append(
            _Chunk(normalized, self.time if start is None else int(start), self._sequence)
        )
        self._sequence += 1
        self._generation += 1
        self._prune()

    def pending(self) -> int:
        """Number of ticks until all enqueued chunks are exhausted."""

        return max((chunk.end - self.time for chunk in self._chunks), default=0)

    def coverage(self) -> int:
        """Number of contiguous ticks available from the current position."""

        if not self._active():
            return 0
        tick = self.time
        while any(chunk.start <= tick < chunk.end for chunk in self._chunks):
            tick += 1
        return tick - self.time

    def has_gap(self) -> bool:
        """Whether pending work exists but cannot produce the current action."""

        return self.pending() > 0 and not self._active()

    def _active(self) -> List[Tuple[_Chunk, int]]:
        return [
            (chunk, self.time - chunk.start)
            for chunk in self._chunks
            if chunk.start <= self.time < chunk.end
        ]

    def _candidates(self) -> List[Tuple[Any, float]]:
        candidates: List[Tuple[Any, float]] = []
        for chunk, position in self._active():
            recency = 1.0 / (1.0 + (self._sequence - 1 - chunk.order))
            candidates.append((chunk.actions[position], self.decay**position * recency))
        return candidates

    def reset(self) -> None:
        self.time = 0
        self._chunks.clear()
        self._sequence = 0
        self._generation += 1

    def _prune(self) -> None:
        self._chunks = [chunk for chunk in self._chunks if chunk.end > self.time]

    def next(self) -> Any:
        """Return the blended action for this tick and advance time."""

        candidates = self._candidates()
        if not candidates:
            raise StopIteration("no active action chunk; add() a chunk first")

        value = self._blend(candidates)
        self.time += 1
        self._prune()
        return value

    def try_next(self) -> Optional[Any]:
        """Return the blended action or ``None`` when this tick has no coverage."""

        if not self._candidates():
            return None
        return self.next()

    def next_batch(self, size: int) -> List[Any]:
        """Return up to ``size`` consecutive actions, stopping at the first gap."""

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
        if total <= 0:  # pragma: no cover - weights are always positive
            return candidates[0][0]

        if all(_is_number(action) for action, _ in candidates):
            return sum(action * weight for action, weight in candidates) / total

        vectors: List[List[float]] = []
        for action, _ in candidates:
            if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
                break
            values = list(action)
            if not values or not all(_is_number(value) for value in values):
                break
            vectors.append(values)
        if len(vectors) == len(candidates) and all(
            len(vector) == len(vectors[0]) for vector in vectors
        ):
            return [
                sum(
                    vector[index] * weight
                    for vector, (_, weight) in zip(vectors, candidates)
                )
                / total
                for index in range(len(vectors[0]))
            ]

        return max(candidates, key=lambda candidate: candidate[1])[0]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "active_chunks": len(self._active()),
            "pending": self.pending(),
            "coverage": self.coverage(),
            "generation": self._generation,
            "decay": self.decay,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "nexus-temporal-ensembler-v1",
            "time": self.time,
            "sequence": self._sequence,
            "generation": self._generation,
            "chunks": [
                {"actions": list(chunk.actions), "start": chunk.start, "order": chunk.order}
                for chunk in self._chunks
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != "nexus-temporal-ensembler-v1":
            raise ValueError("unsupported temporal ensembler checkpoint")
        self.time = int(state.get("time", 0))
        self._sequence = int(state.get("sequence", 0))
        self._generation = int(state.get("generation", 0))
        self._chunks = [
            _Chunk(list(item["actions"]), int(item["start"]), int(item["order"]))
            for item in state.get("chunks", [])
        ]
        self._prune()


class RealtimePolicy:
    """Wrap a chunk-producing model with prefetch and temporal ensembling.

    Typical loop: ``prefetch(next_observation)`` after stepping the environment,
    then ``act(current_observation)`` on the next control tick. If a prefetched
    chunk is ready it is used; otherwise inference is performed synchronously.
    ``model`` is optional so :class:`~nexus.wam.execution.ChunkExecutionPolicy`
    can share the fusion rule without owning a second predictor.
    """

    def __init__(
        self,
        model: Any = None,
        *,
        prefetch: bool = True,
        decay: float = 0.5,
        workers: int = 1,
        chunk_size: Optional[int] = None,
        infer: Optional[Callable[[Any], Any]] = None,
        stale_after: Optional[float] = None,
        deadline: Optional[float] = None,
        fallback: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.model = model
        self.infer = infer
        self.ensemble = TemporalEnsembler(decay=decay)
        self.chunk_size = chunk_size
        self.stale_after = stale_after
        self.deadline = deadline
        self.fallback = fallback
        self._last_observation: Any = None
        self._last_action: Any = None
        self._submit_time: Optional[float] = None
        self._last_stale = False
        self._last_deadline_exceeded = False
        self._last_fallback = False
        self.stats: Dict[str, int] = {
            "actions": 0,
            "sync": 0,
            "prefetched": 0,
            "fallback": 0,
            "fused": 0,
        }
        injector = infer if infer is not None else (
            (lambda obs: self._predict(obs)) if model is not None else None
        )
        self.prefetcher = (
            AsyncPrefetcher(workers=workers, infer=injector)
            if prefetch and injector is not None
            else None
        )

    def _predict(self, observation: Any, **kwargs: Any) -> Any:
        if self.infer is not None:
            return self.infer(observation)
        if self.model is not None and hasattr(self.model, "predict"):
            prediction = self.model.predict(observation, **kwargs)
            if isinstance(prediction, WAMPrediction):
                return prediction.actions
            if isinstance(prediction, Mapping):
                return prediction.get("actions", prediction.get("action"))
            return prediction
        if self.model is not None:
            return self.model.infer(observation, **kwargs)
        return None

    def observe(self, observation: Any) -> None:
        """Remember the current observation for fusion without inferring."""

        self._last_observation = observation

    def predict(self, observation: Any = None) -> Any:
        """Return the most recent predicted action, or infer a fresh one."""

        target = self._last_observation if observation is None else observation
        if target is None:
            return None
        return self._predict(target)

    def should_fuse(self, position: int = 0) -> bool:
        """RTC-style fusion after the first committed action in a chunk."""

        return int(position) > 0 and (self.model is not None or self.infer is not None)

    def fuse(self, current: Any, predicted: Any) -> Any:
        """Blend the committed action with a fresh prediction when possible."""

        if predicted is None:
            return current
        self.stats["fused"] += 1
        return self.ensemble._blend([(current, 0.5), (predicted, 0.5)])

    def prefetch(self, observation: Any, **kwargs: Any) -> None:
        if self.prefetcher is None:
            raise RuntimeError("RealtimePolicy was created without prefetch support")
        import time

        self._last_observation = observation
        self._submit_time = time.monotonic()
        self.prefetcher.submit(observation, chunk_size=self.chunk_size, replace=True)

    def act(self, observation: Any = None, **kwargs: Any) -> Any:
        if observation is not None:
            self._last_observation = observation
        value = self.ensemble.try_next()
        if value is None:
            chunk: Any = None
            if self.prefetcher is not None and self.prefetcher.done():
                chunk = self.prefetcher.take(timeout=0)
                self.stats["prefetched"] += 1
            elif observation is not None:
                chunk = self._predict(observation, **kwargs)
                self.stats["sync"] += 1
            elif self.fallback is not None:
                value = self.fallback(self._last_observation)
                self.stats["fallback"] += 1
                self._last_fallback = True
                self._last_action = value
                return value
            else:
                raise StopIteration("no active action chunk; add() a chunk first")
            self.ensemble.add(chunk)
            value = self.ensemble.next()
        self._last_fallback = False
        self.stats["actions"] += 1
        self._last_action = value
        return value

    def reset(self) -> None:
        self.ensemble.reset()
        if self.prefetcher is not None:
            self.prefetcher.reset()
        self._last_observation = None
        self._last_action = None
        self._submit_time = None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "nexus-realtime-policy-v1",
            "ensemble": self.ensemble.state_dict(),
            "stats": dict(self.stats),
            "last_observation": self._last_observation,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != "nexus-realtime-policy-v1":
            raise ValueError("unsupported realtime policy checkpoint")
        self.ensemble.load_state_dict(state["ensemble"])
        self.stats.update({key: int(value) for key, value in state.get("stats", {}).items()})
        self._last_observation = state.get("last_observation")

    def close(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.close()

    def __enter__(self) -> "RealtimePolicy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["RealtimePolicy", "TemporalEnsembler"]
