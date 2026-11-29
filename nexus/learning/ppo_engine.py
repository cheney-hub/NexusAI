"""Practical PPO engine: linear critic, GAE, minibatches and checkpoints.

``PPO`` remains the dependency-free teaching implementation. ``PPOEngine``
extends it with the pieces needed for a real training loop while keeping the
same ``act`` / ``update`` / ``learn`` surface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ppo import PPO

Transition = Tuple[Tuple[float, ...], int, float, float, Tuple[float, ...], bool]


class ValueFunction:
    """Linear state-value approxmiation ``V(s) = w · s + b``."""

    def __init__(self, lr: float = 0.01) -> None:
        if lr <= 0:
            raise ValueError("value lr must be positive")
        self.lr = lr
        self.weights: Optional[List[float]] = None
        self.bias = 0.0

    def _ensure(self, size: int) -> None:
        if self.weights is None:
            self.weights = [0.0] * size
        elif len(self.weights) != size:
            raise ValueError(f"expected {len(self.weights)} features, got {size}")

    def value(self, state: Sequence[float]) -> float:
        self._ensure(len(state))
        return sum(w * v for w, v in zip(self.weights or [], state)) + self.bias

    def fit(
        self,
        states: Sequence[Sequence[float]],
        targets: Sequence[float],
        epochs: int = 1,
    ) -> None:
        if not states:
            return
        self._ensure(len(states[0]))
        count = len(states)
        for _ in range(epochs):
            grad_w = [0.0] * len(self.weights or [])
            grad_b = 0.0
            for state, target in zip(states, targets):
                error = self.value(state) - target
                grad_b += 2 * error / count
                for index, feature in enumerate(state):
                    grad_w[index] += 2 * error * feature / count
            self.weights = [
                weight - self.lr * grad
                for weight, grad in zip(self.weights or [], grad_w)
            ]
            self.bias -= self.lr * grad_b


class PPOEngine(PPO):
    """PPO with GAE advantages, minibatches, a critic and JSON checkpoints."""

    def __init__(
        self,
        n_actions: int,
        n_features: Optional[int] = None,
        lr: float = 0.1,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip: float = 0.2,
        epochs: int = 4,
        minibatch_size: int = 0,
        value_lr: float = 0.01,
        value_epochs: int = 1,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            n_actions=n_actions,
            n_features=n_features,
            lr=lr,
            gamma=gamma,
            clip=clip,
            epochs=epochs,
            seed=seed,
        )
        if not 0 <= lam <= 1:
            raise ValueError("lam must be between 0 and 1")
        if minibatch_size < 0 or value_epochs < 1:
            raise ValueError("invalid minibatch_size or value_epochs")
        self.lam = lam
        self.minibatch_size = minibatch_size
        self.value = ValueFunction(lr=value_lr)
        self.value_epochs = value_epochs

    def update(self, experiences: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Apply one PPO step using GAE from externally collected transitions."""
        if not experiences:
            raise ValueError("experiences must not be empty")

        transitions: List[Transition] = []
        for experience in experiences:
            state = tuple(float(value) for value in experience["state"])
            action = int(experience["action"])
            if not 0 <= action < self.n_actions:
                raise ValueError(f"action out of range: {action}")
            probability = self.probs(state)[action]
            next_state = tuple(
                float(value) for value in experience.get("next_state", state)
            )
            done = bool(experience.get("done", True))
            transitions.append(
                (state, action, probability, float(experience["reward"]), next_state, done)
            )

        states = [transition[0] for transition in transitions]
        values = [self.value.value(state) for state in states]
        next_values = [
            0.0 if transition[5] else self.value.value(transition[4])
            for transition in transitions
        ]

        advantages_reversed: List[float] = []
        gae = 0.0
        for index in range(len(transitions) - 1, -1, -1):
            delta = (
                transitions[index][3]
                + self.gamma * next_values[index]
                - values[index]
            )
            gae = delta + self.gamma * self.lam * (not transitions[index][5]) * gae
            advantages_reversed.append(gae)
        advantages = list(reversed(advantages_reversed))
        returns = [advantage + value for advantage, value in zip(advantages, values)]

        indices = list(range(len(transitions)))
        self.rng.shuffle(indices)
        batch_size = self.minibatch_size or len(indices)
        applied = 0
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            policy_transitions = [
                (transitions[i][0], transitions[i][1], transitions[i][2], transitions[i][3])
                for i in batch
            ]
            applied += self._update(
                policy_transitions, [advantages[i] for i in batch]
            )

        self.value.fit(states, returns, epochs=self.value_epochs)
        self.baseline += 0.1 * (sum(returns) / len(returns) - self.baseline)
        return {
            "updates": applied,
            "baseline": self.baseline,
            "mean_return": sum(returns) / len(returns),
            "mean_advantage": sum(advantages) / len(advantages),
        }

    def hyperparameters(self) -> Dict[str, Any]:
        return {
            "n_actions": self.n_actions,
            "n_features": self.n_features,
            "lr": self.lr,
            "gamma": self.gamma,
            "lam": self.lam,
            "clip": self.clip,
            "epochs": self.epochs,
            "minibatch_size": self.minibatch_size,
            "value_lr": self.value.lr,
            "value_epochs": self.value_epochs,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "nexus-ppo-engine-v1",
            "hyperparameters": self.hyperparameters(),
            "weights": self.weights,
            "value_weights": self.value.weights,
            "value_bias": self.value.bias,
            "baseline": self.baseline,
        }

    def save(self, path: str | Path) -> Path:
        """Write a JSON checkpoint."""
        destination = Path(path)
        destination.write_text(
            json.dumps(self.state_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "PPOEngine":
        """Restore an engine from a JSON checkpoint."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "nexus-ppo-engine-v1":
            raise ValueError("unsupported checkpoint format")
        engine = cls(**data["hyperparameters"])
        engine.weights = data["weights"]
        engine.value.weights = data["value_weights"]
        engine.value.bias = data["value_bias"]
        engine.baseline = data["baseline"]
        return engine
