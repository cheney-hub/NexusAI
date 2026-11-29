"""A tiny dependency-free multilayer perceptron policy.

The network uses ``tanh`` hidden layers and a softmax output. It exists so
``PPOEngine`` can train non-linear policies without making NumPy or PyTorch a
mandatory dependency. For larger workloads, register a framework-backed model
through the VLA/policy adapter interfaces instead.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .ppo import softmax


class MLPPolicy:
    """Small fully connected policy with manual backpropagation."""

    def __init__(
        self,
        n_actions: int,
        hidden_sizes: Sequence[int] = (32,),
        n_features: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        if n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        hidden = tuple(int(size) for size in hidden_sizes)
        if any(size < 1 for size in hidden):
            raise ValueError("hidden_sizes must contain positive integers")
        self.n_actions = n_actions
        self.hidden_sizes = hidden
        self.n_features = n_features
        self.rng = rng or random.Random()
        self.layer_sizes: Optional[List[int]] = (
            [n_features, *hidden, n_actions] if n_features is not None else None
        )
        self.weights: List[List[List[float]]] = []
        self.biases: List[List[float]] = []

    def ensure(self, state: Sequence[float]) -> None:
        """Initialise lazily once the observation width is known."""
        size = len(state)
        if self.layer_sizes is None:
            self.n_features = size
            self.layer_sizes = [size, *self.hidden_sizes, self.n_actions]
            self.weights = []
            self.biases = []
            for fan_in, fan_out in zip(self.layer_sizes, self.layer_sizes[1:]):
                limit = math.sqrt(6.0 / (fan_in + fan_out))
                self.weights.append(
                    [
                        [self.rng.uniform(-limit, limit) for _ in range(fan_in)]
                        for _ in range(fan_out)
                    ]
                )
                self.biases.append([0.0] * fan_out)
        elif size != self.layer_sizes[0]:
            raise ValueError(f"expected {self.layer_sizes[0]} features, got {size}")

    def _forward(self, state: Sequence[float]) -> List[List[float]]:
        self.ensure(state)
        activations: List[List[float]] = [[float(value) for value in state]]
        last = len(self.weights) - 1
        for layer, (matrix, bias) in enumerate(zip(self.weights, self.biases)):
            scores = [
                sum(weight * value for weight, value in zip(row, activations[layer]))
                + bias[index]
                for index, row in enumerate(matrix)
            ]
            activations.append(softmax(scores) if layer == last else [math.tanh(x) for x in scores])
        return activations

    def probs(self, state: Sequence[float]) -> List[float]:
        """Return action probabilities for ``state``."""
        return self._forward(state)[-1]

    def _gradients(
        self, state: Sequence[float], dlogits: Sequence[float]
    ) -> Tuple[List[List[List[float]]], List[List[float]]]:
        """Backpropagate output-layer gradients into every weight and bias."""
        if len(dlogits) != self.n_actions:
            raise ValueError(f"expected {self.n_actions} output gradients")
        activations = self._forward(state)
        delta = [float(value) for value in dlogits]
        grad_weights: List[List[List[float]]] = []
        grad_biases: List[List[float]] = []

        for layer in range(len(self.weights) - 1, -1, -1):
            previous = activations[layer]
            grad_weights.append(
                [
                    [delta[row] * value for value in previous]
                    for row in range(len(self.weights[layer]))
                ]
            )
            grad_biases.append(list(delta))
            if layer == 0:
                break
            hidden = activations[layer]
            delta = [
                sum(delta[row] * self.weights[layer][row][index] for row in range(len(delta)))
                * (1.0 - hidden[index] * hidden[index])
                for index in range(len(hidden))
            ]

        grad_weights.reverse()
        grad_biases.reverse()
        return grad_weights, grad_biases

    def apply_gradient(
        self,
        state: Sequence[float],
        dlogits: Sequence[float],
        lr: float,
    ) -> None:
        """Apply gradient ascent with learning rate ``lr``."""
        grad_weights, grad_biases = self._gradients(state, dlogits)
        for layer, (matrix, gradient) in enumerate(zip(self.weights, grad_weights)):
            self.weights[layer] = [
                [weight + lr * delta for weight, delta in zip(row, grad_row)]
                for row, grad_row in zip(matrix, gradient)
            ]
            self.biases[layer] = [
                bias + lr * delta
                for bias, delta in zip(self.biases[layer], grad_biases[layer])
            ]

    def state_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable snapshot."""
        return {
            "n_actions": self.n_actions,
            "hidden_sizes": list(self.hidden_sizes),
            "n_features": self.n_features,
            "layer_sizes": list(self.layer_sizes or []),
            "weights": self.weights,
            "biases": self.biases,
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        """Restore a snapshot created by :meth:`state_dict`."""
        if tuple(data["hidden_sizes"]) != self.hidden_sizes:
            raise ValueError("hidden_sizes in checkpoint does not match policy")
        if data["n_actions"] != self.n_actions:
            raise ValueError("n_actions in checkpoint does not match policy")
        self.n_features = data["n_features"]
        self.layer_sizes = list(data["layer_sizes"]) if data["layer_sizes"] else None
        self.weights = [[[float(v) for v in row] for row in layer] for layer in data["weights"]]
        self.biases = [[float(v) for v in layer] for layer in data["biases"]]
