"""A compact, dependency-free PPO for small discrete action spaces.

Both the legacy Gym-style API and the modern Gymnasium API are accepted:

* ``reset()`` may return ``obs`` or ``(obs, info)``
* ``step(action)`` may return 3, 4 or 5 values; a 5-value result is treated as
  ``(obs, reward, terminated, truncated, info)``
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Transition = Tuple[Tuple[float, ...], int, float, float]


def unpack_reset(result: Any) -> Tuple[Any, Dict[str, Any]]:
    """Normalise ``reset()`` output to ``(observation, info)``."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
        return result[0], dict(result[1])
    return result, {}


def unpack_step(outcome: Sequence[Any]) -> Tuple[Any, float, bool, Dict[str, Any], bool, bool]:
    """Normalise ``step()`` output.

    Returns ``(observation, reward, episode_done, info, terminated, truncated)``.
    Only a natural ``terminated`` stops value bootstrapping; ``truncated`` ends
    the episode but still represents a state with future value.
    """
    if len(outcome) == 5:
        observation, reward, terminated, truncated, info = outcome
        terminated, truncated = bool(terminated), bool(truncated)
        return (
            observation,
            float(reward),
            terminated or truncated,
            dict(info or {}),
            terminated,
            truncated,
        )
    if len(outcome) == 4:
        observation, reward, done, info = outcome
        done = bool(done)
        return observation, float(reward), done, dict(info or {}), done, False
    if len(outcome) == 3:
        observation, reward, done = outcome
        done = bool(done)
        return observation, float(reward), done, {}, done, False
    raise ValueError(f"step() must return 3, 4 or 5 values, got {len(outcome)}")


class PPO:
    """Clipped surrogate policy gradient with a linear softmax policy."""

    def __init__(
        self,
        n_actions: int,
        n_features: Optional[int] = None,
        lr: float = 0.1,
        gamma: float = 0.95,
        clip: float = 0.2,
        epochs: int = 4,
        seed: Optional[int] = None,
    ) -> None:
        if n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        if lr <= 0 or not 0 <= gamma <= 1 or clip <= 0 or epochs < 1:
            raise ValueError("invalid hyperparameters")
        self.n_actions = n_actions
        self.n_features = n_features
        self.lr = lr
        self.gamma = gamma
        self.clip = clip
        self.epochs = epochs
        self.rng = random.Random(seed)
        self.weights: Optional[List[List[float]]] = None
        self.baseline = 0.0
        self.steps = 0
        self.episodes = 0

    def rng_state(self) -> List[Any]:
        """Return a JSON-serialisable snapshot of the sampling RNG."""

        return list(self.rng.getstate())

    def load_rng_state(self, state: Sequence[Any]) -> None:
        """Restore an RNG snapshot created by :meth:`rng_state`."""

        def restore(value: Any) -> Any:
            if isinstance(value, (list, tuple)):
                return tuple(restore(item) for item in value)
            return value

        restored = restore(state)
        if not isinstance(restored, tuple) or len(restored) != 3:
            raise ValueError("invalid RNG state in checkpoint")
        self.rng.setstate(restored)

    def training_state(self) -> Dict[str, Any]:
        """Counters needed to resume a long-running training job."""

        return {"steps": self.steps, "episodes": self.episodes}

    def load_training_state(self, state: Mapping[str, Any]) -> None:
        self.steps = int(state.get("steps", 0))
        self.episodes = int(state.get("episodes", 0))

    def _ensure_weights(self, state: Sequence[float]) -> None:
        size = len(state)
        if self.n_features is None:
            self.n_features = size
        elif size != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {size}")
        if self.weights is None:
            self.weights = [
                [self.rng.uniform(-0.1, 0.1) for _ in range(size)]
                for _ in range(self.n_actions)
            ]

    def probs(self, state: Sequence[float]) -> List[float]:
        """Return action probabilities for ``state``."""
        self._ensure_weights(state)
        scores = [
            sum(w * value for w, value in zip(row, state))
            for row in self.weights or []
        ]
        return softmax(scores)

    def act(self, state: Sequence[float], greedy: bool = False) -> int:
        """Sample an action, or take the highest-probability one."""
        probabilities = self.probs(state)
        if greedy:
            return max(range(len(probabilities)), key=probabilities.__getitem__)
        threshold = self.rng.random()
        cumulative = 0.0
        for action, probability in enumerate(probabilities):
            cumulative += probability
            if threshold <= cumulative:
                return action
        return self.n_actions - 1

    def update(self, experiences: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Apply one PPO step to externally collected transitions.

        Each experience needs ``state``, ``action`` and ``reward``. This is
        the online counterpart of :meth:`learn`, so a graph can collect and
        feed transitions itself.
        """
        if not experiences:
            raise ValueError("experiences must not be empty")

        transitions: List[Transition] = []
        for experience in experiences:
            state = tuple(float(value) for value in experience["state"])
            action = int(experience["action"])
            if not 0 <= action < self.n_actions:
                raise ValueError(f"action out of range: {action}")
            probability = self.probs(state)[action]
            transitions.append((state, action, probability, float(experience["reward"])))

        returns = self._discounted_returns(transitions)
        advantages = [value - self.baseline for value in returns]
        applied = self._update(transitions, advantages)
        self.steps += len(transitions)
        self.baseline += 0.1 * (sum(returns) / len(returns) - self.baseline)
        return {
            "updates": applied,
            "baseline": self.baseline,
            "mean_return": sum(returns) / len(returns),
        }

    def learn(self, env: Any, episodes: int = 100, max_steps: int = 20) -> Dict[str, Any]:
        """Collect episodes and update the policy; return training statistics."""
        if episodes < 1 or max_steps < 1:
            raise ValueError("episodes and max_steps must be >= 1")

        episode_rewards: List[float] = []
        updates = 0
        truncated_total = 0
        last_stats: Dict[str, Any] = {}
        for _ in range(episodes):
            self.episodes += 1
            state, _ = unpack_reset(env.reset())
            experiences: List[Dict[str, Any]] = []
            total_reward = 0.0
            for step_index in range(max_steps):
                action = self.act(state)
                next_state, reward, episode_done, _, terminated, truncated = unpack_step(
                    env.step(action)
                )
                # Reaching our own step budget is a truncation, not a terminal state.
                if step_index == max_steps - 1 and not episode_done:
                    truncated = True
                experiences.append(
                    {
                        "state": state,
                        "action": action,
                        "reward": reward,
                        "next_state": next_state,
                        # Only natural termination removes future value.
                        "done": terminated,
                        "terminated": terminated,
                        "truncated": truncated,
                    }
                )
                total_reward += reward
                state = next_state
                if episode_done:
                    break

            last_stats = self.update(experiences)
            updates += last_stats["updates"]
            truncated_total += int(last_stats.get("truncated", 0))
            episode_rewards.append(total_reward)

        tail = episode_rewards[-min(10, len(episode_rewards)) :]
        return {
            "episodes": episodes,
            "mean_reward": sum(tail) / len(tail),
            "best_reward": max(episode_rewards),
            "updates": updates,
            "truncated": truncated_total,
            **{
                key: value
                for key, value in last_stats.items()
                if key not in ("updates", "truncated")
            },
        }

    def _discounted_returns(self, transitions: List[Transition]) -> List[float]:
        returns = [0.0] * len(transitions)
        running = 0.0
        for index in range(len(transitions) - 1, -1, -1):
            running = transitions[index][3] + self.gamma * running
            returns[index] = running
        return returns

    def _update(self, transitions: List[Transition], advantages: List[float]) -> int:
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
                for candidate in range(self.n_actions):
                    indicator = 1.0 if candidate == action else 0.0
                    gradient = scale * (indicator - probabilities[candidate])
                    for index, value in enumerate(state):
                        self.weights[candidate][index] += self.lr * gradient * value
                applied += 1
        return applied


def softmax(scores: Sequence[float]) -> List[float]:
    """Numerically stable softmax."""
    peak = max(scores)
    exponentials = [math.exp(score - peak) for score in scores]
    total = sum(exponentials)
    return [value / total for value in exponentials]
