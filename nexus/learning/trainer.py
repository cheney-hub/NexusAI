"""A tiny trainer: fit a linear model with plain-Python SGD."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def _rows(x: Sequence[Any]) -> List[List[float]]:
    values = list(x)
    if not values:
        raise ValueError("x must not be empty")
    if all(isinstance(value, (int, float)) for value in values):
        return [[float(value)] for value in values]
    return [[float(value) for value in row] for row in values]


class Trainer:
    """Fit ``y = weights @ x + bias`` by mini-batch gradient descent."""

    def __init__(self, lr: float = 0.05, epochs: int = 200) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        self.lr = lr
        self.epochs = epochs
        self.weights: List[float] = []
        self.bias = 0.0
        self.history: List[float] = []
        self._fitted = False

    def fit(
        self, x: Sequence[Any], y: Sequence[float], *, epochs: Optional[int] = None
    ) -> Dict[str, Any]:
        """Train on ``x``/``y``; return weights, bias and the MSE history."""
        rows = _rows(x)
        targets = [float(value) for value in y]
        if len(rows) != len(targets):
            raise ValueError("x and y must have the same length")
        n_features = len(rows[0])
        if any(len(row) != n_features for row in rows):
            raise ValueError("all rows in x must have the same length")

        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.history = []
        self._fitted = True
        rounds = self.epochs if epochs is None else epochs
        count = len(rows)

        for _ in range(rounds):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            loss = 0.0
            for row, target in zip(rows, targets):
                error = sum(w * v for w, v in zip(self.weights, row)) + self.bias - target
                loss += error * error
                grad_b += 2 * error / count
                for index, value in enumerate(row):
                    grad_w[index] += 2 * error * value / count
            self.weights = [w - self.lr * grad for w, grad in zip(self.weights, grad_w)]
            self.bias -= self.lr * grad_b
            self.history.append(loss / count)

        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "history": list(self.history),
        }

    def predict(self, x: Sequence[Any]) -> List[float]:
        """Return predictions; call :meth:`fit` first."""
        if not self._fitted:
            raise RuntimeError("call fit() before predict()")
        return [
            sum(w * v for w, v in zip(self.weights, row)) + self.bias
            for row in _rows(x)
        ]
