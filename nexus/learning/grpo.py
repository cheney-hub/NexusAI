"""Group Relative Policy Optimization (dependency-free).

GRPO replaces a learned critic with advantages computed inside a group of
rollouts that start from the same prompt/observation. This implementation
keeps the clipped PPO surrogate and adds an explicit KL penalty to a snapshot
of the policy taken before each update. It works with the same transition
mappings as :class:`~nexus.learning.ppo_engine.PPOEngine`, so graph-driven and
parallel rollout collectors can feed it directly.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..checkpoint import default_store
from .ppo import PPO, softmax
from .rollout import collect_episode

Transition = Tuple[Tuple[float, ...], int, float, float, float]


class GRPO(PPO):
    """Clipped policy gradient with group-relative advantages."""

    CHECKPOINT_FORMAT = "nexus-grpo-v1"

    def __init__(
        self,
        n_actions: int,
        n_features: Optional[int] = None,
        lr: float = 0.01,
        gamma: float = 0.95,
        clip: float = 0.2,
        epochs: int = 2,
        group_size: int = 4,
        beta: float = 0.01,
        epsilon: float = 1e-8,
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
        if group_size < 2:
            raise ValueError("group_size must be at least 2")
        if beta < 0 or epsilon <= 0:
            raise ValueError("beta must be non-negative and epsilon must be positive")
        self.group_size = int(group_size)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.seed = seed

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _std(self, values: Sequence[float]) -> float:
        mean = self._mean(values)
        if len(values) < 2:
            return 0.0
        return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))

    @staticmethod
    def _returns(transitions: Sequence[Mapping[str, Any]], gamma: float) -> List[float]:
        returns = [0.0] * len(transitions)
        running = 0.0
        for index in range(len(transitions) - 1, -1, -1):
            item = transitions[index]
            terminated = bool(item.get("terminated", item.get("done", False)))
            running = float(item["reward"]) + (0.0 if terminated else gamma * running)
            returns[index] = running
        return returns

    def _reference_probs(self, state: Sequence[float], weights: Sequence[Sequence[float]]) -> List[float]:
        scores = [
            sum(weight * value for weight, value in zip(row, state))
            for row in weights
        ]
        return softmax(scores)

    def update(self, groups: Sequence[Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
        """Apply one GRPO step to a list of rollout groups.

        Each group is a list of trajectories; a trajectory is a list of
        transition mappings with ``state``, ``action`` and ``reward``.
        """

        if not groups:
            raise ValueError("groups must not be empty")

        flat: List[Transition] = []
        group_scores: List[float] = []
        for group in groups:
            if not group:
                continue
            scored: List[Tuple[List[Mapping[str, Any]], float]] = []
            for trajectory in group:
                experiences = [trajectory] if isinstance(trajectory, Mapping) else trajectory
                if not experiences:
                    continue
                transitions: List[Mapping[str, Any]] = []
                for experience in experiences:
                    state = tuple(float(value) for value in experience["state"])
                    action = int(experience["action"])
                    if not 0 <= action < self.n_actions:
                        raise ValueError(f"action out of range: {action}")
                    old_probability = self.probs(state)[action]
                    transitions.append(
                        {
                            "state": state,
                            "action": action,
                            "reward": float(experience["reward"]),
                            "terminated": bool(
                                experience.get("terminated", experience.get("done", False))
                            ),
                            "old_probability": old_probability,
                        }
                    )
                score = sum(self._returns(transitions, self.gamma))
                scored.append((transitions, score))

            scores = [score for _, score in scored]
            group_scores.extend(scores)
            mean = self._mean(scores)
            deviation = self._std(scores)
            for transitions, score in scored:
                advantage = (
                    (score - mean) / (deviation + self.epsilon)
                    if deviation > self.epsilon
                    else 0.0
                )
                for item in transitions:
                    flat.append(
                        (
                            item["state"],
                            item["action"],
                            item["old_probability"],
                            score,
                            advantage,
                        )
                    )

        if not flat:
            raise ValueError("groups must contain at least one transition")
        self.steps += len(flat)
        reference = copy.deepcopy(self.weights)
        applied = 0
        kl_values: List[float] = []
        for _ in range(self.epochs):
            for state, action, old_probability, _, advantage in flat:
                probabilities = self.probs(state)
                current = probabilities[action]
                ratio = current / old_probability if old_probability > 1e-12 else 1.0
                clipped = min(max(ratio, 1.0 - self.clip), 1.0 + self.clip)
                if (advantage >= 0 and ratio > 1.0 + self.clip) or (
                    advantage < 0 and ratio < 1.0 - self.clip
                ):
                    continue

                scale = advantage * ratio if old_probability > 1e-12 else 0.0
                dlogits = [
                    scale * ((1.0 if candidate == action else 0.0) - probability)
                    for candidate, probability in enumerate(probabilities)
                ]
                if reference is not None and self.beta:
                    ref_probs = self._reference_probs(state, reference)
                    kl = sum(
                        probability
                        * math.log(max(probability, 1e-12) / max(reference_probability, 1e-12))
                        for probability, reference_probability in zip(probabilities, ref_probs)
                    )
                    kl_values.append(kl)
                    for index, (probability, reference_probability) in enumerate(
                        zip(probabilities, ref_probs)
                    ):
                        log_ratio = math.log(
                            max(probability, 1e-12) / max(reference_probability, 1e-12)
                        )
                        dlogits[index] -= self.beta * (
                            probability * (log_ratio + 1.0) - reference_probability
                        )

                self._ensure_weights(state)
                for candidate, gradient in enumerate(dlogits):
                    for index, value in enumerate(state):
                        self.weights[candidate][index] += self.lr * gradient * value
                applied += 1

        advantages = [item[4] for item in flat]
        return {
            "updates": applied,
            "groups": len(groups),
            "transitions": len(flat),
            "mean_advantage": self._mean(advantages),
            "advantage_std": self._std(advantages),
            "mean_reward": self._mean(group_scores),
            "kl": self._mean(kl_values),
        }

    def learn(self, env: Any, episodes: int = 100, max_steps: int = 20) -> Dict[str, Any]:
        """Collect ``group_size`` rollouts per episode and run GRPO updates.

        The same environment instance is reset for every rollout, matching the
        prompt-group view of GRPO. For stateless or seeded toy environments the
        rollouts share an initial observation; for Gym environments they may
        start from different states, which is still a valid practical group.
        """

        if episodes < 1 or max_steps < 1:
            raise ValueError("episodes and max_steps must be >= 1")
        rewards: List[float] = []
        last_stats: Dict[str, Any] = {}
        total_updates = 0
        truncated = 0
        for _ in range(episodes):
            self.episodes += 1
            trajectories: List[List[Dict[str, Any]]] = []
            for _ in range(self.group_size):
                experiences, reward, count = collect_episode(env, self, max_steps)
                trajectories.append(experiences)
                rewards.append(reward)
                truncated += count
            last_stats = self.update([trajectories])
            total_updates += int(last_stats["updates"])
        tail = rewards[-min(10, len(rewards)) :]
        return {
            "episodes": episodes,
            "mean_reward": sum(tail) / len(tail),
            "best_reward": max(rewards),
            "updates": total_updates,
            "truncated": truncated,
            **{
                key: value
                for key, value in last_stats.items()
                if key not in ("updates", "groups")
            },
        }

    def hyperparameters(self) -> Dict[str, Any]:
        return {
            "n_actions": self.n_actions,
            "n_features": self.n_features,
            "lr": self.lr,
            "gamma": self.gamma,
            "clip": self.clip,
            "epochs": self.epochs,
            "group_size": self.group_size,
            "beta": self.beta,
            "epsilon": self.epsilon,
            "seed": self.seed,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": self.CHECKPOINT_FORMAT,
            "checkpoint_version": 2,
            "hyperparameters": self.hyperparameters(),
            "weights": self.weights,
            "baseline": self.baseline,
            "rng_state": self.rng_state(),
            "training_state": self.training_state(),
        }

    def save(self, path: str | Path) -> Path:
        return default_store.save(path, self.state_dict())

    @classmethod
    def load(cls, path: str | Path) -> "GRPO":
        data = default_store.load(path)
        if data.get("format") != cls.CHECKPOINT_FORMAT:
            raise ValueError("unsupported GRPO checkpoint format")
        engine = cls(**data["hyperparameters"])
        engine.weights = data.get("weights")
        engine.baseline = data.get("baseline", 0.0)
        # Legacy checkpoints did not persist RNG/counters; restore safe defaults.
        engine.load_rng_state(data.get("rng_state", engine.rng_state()))
        engine.load_training_state(data.get("training_state", {}))
        return engine
