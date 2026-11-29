"""Optional Gymnasium adapter (install with ``pip install -e '.[gym]'``).

The adapter now exposes the modern Gymnasium API directly:

* ``reset(seed=..., options=...) -> (observation, info)``
* ``step(action) -> (observation, reward, terminated, truncated, info)``

:class:`~nexus.learning.ppo.PPO` accepts both this and the legacy API, so
termination and truncation are handled correctly during value bootstrapping.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .ppo import unpack_reset


def _as_features(observation: Any) -> List[float]:
    """Flatten a numeric observation into a list of floats."""
    if hasattr(observation, "tolist"):
        observation = observation.tolist()
    if isinstance(observation, (int, float)):
        return [float(observation)]
    if isinstance(observation, (list, tuple)):
        features: List[float] = []
        for value in observation:
            if isinstance(value, (list, tuple)):
                features.extend(float(item) for item in value)
            else:
                features.append(float(value))
        return features
    raise TypeError(f"unsupported observation type: {type(observation).__name__}")


class GymEnvAdapter:
    """Expose a discrete-action Gymnasium environment to NexusAI."""

    def __init__(
        self,
        env_id: str,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        try:
            import gymnasium as gym  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Gymnasium support requires: python -m pip install -e '.[gym]'"
            ) from exc
        self.env = gym.make(env_id, render_mode=render_mode) if render_mode else gym.make(env_id)
        self.seed = seed
        self._first_reset = True
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space
        if not hasattr(self.action_space, "n"):
            raise ValueError("GymEnvAdapter only supports discrete action spaces")
        self.n_actions = int(self.action_space.n)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[float], Dict[str, Any]]:
        """Reset with Gymnasium seeding semantics; return ``(obs, info)``."""
        reset_seed = seed
        if reset_seed is None and self._first_reset:
            reset_seed = self.seed
        result = self.env.reset(seed=reset_seed, options=options)
        observation, info = unpack_reset(result)
        self._first_reset = False
        return _as_features(observation), dict(info or {})

    def step(
        self, action: int
    ) -> Tuple[List[float], float, bool, bool, Dict[str, Any]]:
        """Return the full Gymnasium 5-tuple."""
        outcome = self.env.step(int(action))
        if len(outcome) == 5:
            observation, reward, terminated, truncated, info = outcome
        elif len(outcome) == 4:
            observation, reward, done, info = outcome
            terminated, truncated = bool(done), False
        else:
            raise ValueError(f"step() must return 4 or 5 values, got {len(outcome)}")
        return (
            _as_features(observation),
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info or {}),
        )

    def legacy_reset(self) -> List[float]:
        """Compatibility helper returning only the observation."""
        return self.reset()[0]

    def legacy_step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        """Compatibility helper returning the legacy 4-tuple."""
        observation, reward, terminated, truncated, info = self.step(action)
        return observation, reward, terminated or truncated, info

    def render(self) -> Any:
        return self.env.render()

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> "GymEnvAdapter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
