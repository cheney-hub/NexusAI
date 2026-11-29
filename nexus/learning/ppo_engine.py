"""Practical PPO engine: GAE, minibatches, optional MLP and checkpoints.

``PPO`` remains the dependency-free teaching implementation. ``PPOEngine``
adds the pieces needed for a real training loop: a critic, Generalized
Advantage Estimation, per-minibatch advantage normalization, optional pure
Python MLP policies, correct Gymnasium truncation handling and JSON
checkpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..checkpoint import default_store
from .mlp import MLPPolicy
from .ppo import PPO

Transition = Tuple[Tuple[float, ...], int, float, float]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _standardise(values: Sequence[float]) -> List[float]:
    """Normalise a minibatch; constant batches are centred without dividing by 0."""
    if not values:
        return []
    mean = _mean(values)
    deviation = _std(values)
    if deviation < 1e-8:
        return [value - mean for value in values]
    return [(value - mean) / deviation for value in values]


class ValueFunction:
    """Linear state-value approximation ``V(s) = w · s + b``."""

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

    CHECKPOINT_FORMAT = "nexus-ppo-engine-v2"
    LEGACY_FORMAT = "nexus-ppo-engine-v1"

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
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        hidden_sizes: Sequence[int] = (),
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
        if ent_coef < 0:
            raise ValueError("ent_coef must be non-negative")
        self.lam = lam
        self.minibatch_size = minibatch_size
        self.value = ValueFunction(lr=value_lr)
        self.value_epochs = value_epochs
        self.normalize_advantage = bool(normalize_advantage)
        self.ent_coef = float(ent_coef)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.policy_type = "mlp" if self.hidden_sizes else "linear"
        self._mlp: Optional[MLPPolicy] = (
            MLPPolicy(n_actions, self.hidden_sizes, n_features, self.rng)
            if self.hidden_sizes
            else None
        )

    def probs(self, state: Sequence[float]) -> List[float]:
        """Action probabilities from the linear or MLP policy."""
        if self._mlp is not None:
            return self._mlp.probs(state)
        return super().probs(state)

    def update(self, experiences: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Apply one PPO step using GAE from externally collected transitions.

        ``terminated=False, truncated=True`` still bootstraps from the next
        state, matching the Gymnasium :class:`TimeLimit` semantics. Legacy
        transitions with only ``done`` are treated as natural terminations.
        """
        if not experiences:
            raise ValueError("experiences must not be empty")

        transitions: List[Transition] = []
        next_states: List[Tuple[float, ...]] = []
        terminated_flags: List[bool] = []
        truncated_flags: List[bool] = []
        for experience in experiences:
            state = tuple(float(value) for value in experience["state"])
            action = int(experience["action"])
            if not 0 <= action < self.n_actions:
                raise ValueError(f"action out of range: {action}")
            probability = self.probs(state)[action]
            next_state = tuple(
                float(value) for value in experience.get("next_state", state)
            )
            terminated = bool(experience.get("terminated", experience.get("done", True)))
            truncated = bool(experience.get("truncated", False))
            transitions.append((state, action, probability, float(experience["reward"])))
            next_states.append(next_state)
            terminated_flags.append(terminated)
            truncated_flags.append(truncated)
            if self._mlp is not None:
                self.n_features = self._mlp.n_features

        states = [transition[0] for transition in transitions]
        values = [self.value.value(state) for state in states]
        next_values = [
            0.0 if terminated else self.value.value(next_state)
            for next_state, terminated in zip(next_states, terminated_flags)
        ]

        advantages_reversed: List[float] = []
        gae = 0.0
        for index in range(len(transitions) - 1, -1, -1):
            delta = (
                transitions[index][3]
                + self.gamma * next_values[index]
                - values[index]
            )
            gae = (
                delta
                + self.gamma
                * self.lam
                * (0.0 if terminated_flags[index] else 1.0)
                * gae
            )
            advantages_reversed.append(gae)
        advantages = list(reversed(advantages_reversed))
        returns = [advantage + value for advantage, value in zip(advantages, values)]

        indices = list(range(len(transitions)))
        self.rng.shuffle(indices)
        self.steps += len(transitions)
        batch_size = self.minibatch_size or len(indices)
        applied = 0
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            batch_advantages = (
                _standardise([advantages[index] for index in batch])
                if self.normalize_advantage and len(batch) > 1
                else [advantages[index] for index in batch]
            )
            policy_transitions = [
                (transitions[index][0], transitions[index][1], transitions[index][2], transitions[index][3])
                for index in batch
            ]
            applied += self._update(policy_transitions, batch_advantages)

        self.value.fit(states, returns, epochs=self.value_epochs)
        self.baseline += 0.1 * (sum(returns) / len(returns) - self.baseline)
        return {
            "updates": applied,
            "baseline": self.baseline,
            "mean_return": sum(returns) / len(returns),
            "mean_advantage": sum(advantages) / len(advantages),
            "advantage_std": _std(advantages),
            "truncated": sum(truncated_flags),
        }

    def _update(self, transitions: List[Transition], advantages: List[float]) -> int:
        """Clipped policy-gradient update for linear or MLP policies."""
        applied = 0
        for _ in range(self.epochs):
            for (state, action, old_probability, _), advantage in zip(
                transitions, advantages
            ):
                probabilities = self.probs(state)
                current = probabilities[action]
                ratio = current / old_probability if old_probability > 1e-12 else 1.0
                if (advantage >= 0 and ratio > 1 + self.clip) or (
                    advantage < 0 and ratio < 1 - self.clip
                ):
                    continue
                scale = advantage * (ratio if old_probability > 1e-12 else 0.0)
                dlogits = [
                    scale * ((1.0 if candidate == action else 0.0) - probability)
                    for candidate, probability in enumerate(probabilities)
                ]
                if self.ent_coef:
                    entropy = -sum(
                        probability * math.log(max(probability, 1e-12))
                        for probability in probabilities
                    )
                    dlogits = [
                        value
                        - self.ent_coef
                        * probability
                        * (math.log(max(probability, 1e-12)) + entropy)
                        for value, probability in zip(dlogits, probabilities)
                    ]

                if self._mlp is not None:
                    self._mlp.apply_gradient(state, dlogits, self.lr)
                else:
                    self._ensure_weights(state)
                    for candidate, gradient in enumerate(dlogits):
                        for index, value in enumerate(state):
                            self.weights[candidate][index] += self.lr * gradient * value
                applied += 1
        return applied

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
            "normalize_advantage": self.normalize_advantage,
            "ent_coef": self.ent_coef,
            "hidden_sizes": list(self.hidden_sizes),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": self.CHECKPOINT_FORMAT,
            "checkpoint_version": 2,
            "hyperparameters": self.hyperparameters(),
            "policy": self.policy_type,
            "weights": self.weights,
            "value_weights": self.value.weights,
            "value_bias": self.value.bias,
            "baseline": self.baseline,
            "mlp": self._mlp.state_dict() if self._mlp is not None else None,
            "rng_state": self.rng_state(),
            "training_state": self.training_state(),
        }

    def save(self, path: str | Path) -> Path:
        """Write an atomic JSON checkpoint, creating parent directories if needed."""
        return default_store.save(path, self.state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "PPOEngine":
        """Restore an engine from a v1 or v2 JSON checkpoint."""
        data = default_store.load(path)
        if data.get("format") not in (cls.CHECKPOINT_FORMAT, cls.LEGACY_FORMAT):
            raise ValueError("unsupported checkpoint format")
        hyperparameters = dict(data["hyperparameters"])
        if data["format"] == cls.LEGACY_FORMAT:
            # v1 used raw advantages and had no MLP option.
            hyperparameters.setdefault("normalize_advantage", False)
            hyperparameters.setdefault("ent_coef", 0.0)
            hyperparameters.setdefault("hidden_sizes", ())
        engine = cls(**hyperparameters)
        engine.weights = data.get("weights")
        engine.value.weights = data.get("value_weights")
        engine.value.bias = data.get("value_bias", 0.0)
        engine.baseline = data.get("baseline", 0.0)
        if data.get("mlp"):
            if engine._mlp is None:
                raise ValueError("checkpoint contains MLP weights for a linear engine")
            engine._mlp.load_state_dict(data["mlp"])
            engine.n_features = engine._mlp.n_features
        # Legacy checkpoints did not persist RNG/counters; restore safe defaults.
        engine.load_rng_state(data.get("rng_state", engine.rng_state()))
        engine.load_training_state(data.get("training_state", {}))
        return engine
