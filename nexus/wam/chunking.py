"""Action chunking and real-time temporal ensembling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
    """

    def __init__(self, decay: float = 0.5) -> None:
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        self.decay = float(decay)
        self.time = 0
        self._chunks: List[_Chunk] = []
        self._sequence = 0

    def __len__(self) -> int:
        return self.pending()

    def __bool__(self) -> bool:
        return self.pending() > 0

    def add(self, actions: Any, *, start: Optional[int] = None) -> None:
        """Enqueue a chunk; ``start`` defaults to the current control tick."""

        normalized = actions_as_list(actions)
        if not normalized:
            return
        self._chunks.append(
            _Chunk(normalized, self.time if start is None else int(start), self._sequence)
        )
        self._sequence += 1
        self._prune()

    def pending(self) -> int:
        """Number of ticks until all enqueued chunks are exhausted."""

        return max((chunk.end - self.time for chunk in self._chunks), default=0)

    def reset(self) -> None:
        self.time = 0
        self._chunks.clear()
        self._sequence = 0

    def _prune(self) -> None:
        self._chunks = [chunk for chunk in self._chunks if chunk.end > self.time]

    def next(self) -> Any:
        """Return the blended action for this tick and advance time."""

        candidates: List[Tuple[Any, float]] = []
        for chunk in self._chunks:
            if not chunk.start <= self.time < chunk.end:
                continue
            position = self.time - chunk.start
            recency = 1.0 / (1.0 + (self._sequence - 1 - chunk.order))
            candidates.append((chunk.actions[position], self.decay**position * recency))
        if not candidates:
            raise StopIteration("no active action chunk; add() a chunk first")

        value = self._blend(candidates)
        self.time += 1
        self._prune()
        return value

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
                sum(vector[index] * weight for vector, (_, weight) in zip(vectors, candidates))
                / total
                for index in range(len(vectors[0]))
            ]

        return max(candidates, key=lambda candidate: candidate[1])[0]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "active_chunks": len(self._chunks),
            "pending": self.pending(),
            "decay": self.decay,
        }


class RealtimePolicy:
    """Wrap a chunk-producing model with prefetch and temporal ensembling.

    Typical loop: ``prefetch(next_observation)`` after stepping the environment,
    then ``act(current_observation)`` on the next control tick. If a prefetched
    chunk is ready it is used; otherwise inference is performed synchronously.
    """

    def __init__(
        self, model: Any, *, prefetch: bool = True, decay: float = 0.5, workers: int = 1
    ) -> None:
        self.model = model
        self.ensemble = TemporalEnsembler(decay=decay)
        self.prefetcher = AsyncPrefetcher(workers=workers) if prefetch else None

    def _predict(self, observation: Any, **kwargs: Any) -> Any:
        if hasattr(self.model, "predict"):
            prediction = self.model.predict(observation, **kwargs)
            if isinstance(prediction, WAMPrediction):
                return prediction.actions
            if isinstance(prediction, Mapping):
                return prediction.get("actions", prediction.get("action"))
            return prediction
        return self.model.infer(observation, **kwargs)

    def prefetch(self, observation: Any, **kwargs: Any) -> None:
        if self.prefetcher is None:
            raise RuntimeError("RealtimePolicy was created with prefetch=False")
        self.prefetcher.submit(lambda: self._predict(observation, **kwargs))

    def act(self, observation: Any = None, **kwargs: Any) -> Any:
        if self.ensemble.pending() == 0:
            chunk: Any = None
            if self.prefetcher is not None and self.prefetcher.ready():
                chunk = self.prefetcher.take(timeout=0)
            elif observation is None:
                raise ValueError("observation is required when no chunk is prefetched")
            else:
                chunk = self._predict(observation, **kwargs)
            self.ensemble.add(chunk)
        return self.ensemble.next()

    def close(self) -> None:
        if self.prefetcher is not None:
            self.prefetcher.close()

    def __enter__(self) -> "RealtimePolicy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
