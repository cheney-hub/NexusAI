"""Optional Gymnasium adapter (install with ``pip install -e '.[gym]'``)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _as_features(observation: Any) -> List[float]:
    if hasattr(observation, "tolist"):
        observation = observation.tolist()
    if isinstance(observation, (int, float)):
        return [float(observation)]
    if isinstance(observation, (list, tuple)):
        return [float(value) for value in observation]
    raise TypeError(f"unsupported observation type: {type(observation).__name__}")


class GymEnvAdapter:
    """Expose a discrete-action Gymnasium env as a NexusAI env."""

    def __init__(self, env_id: str, seed: Optional[int] = None) -> None:
        try:
            import gymnasium as gym  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Gymnasium support requires: python -m pip install -e '.[gym]'"
            ) from exc
        self.env = gym.make(env_id)
        self.seed = seed
        if not hasattr(self.env.action_space, "n"):
            raise ValueError("GymEnvAdapter only supports discrete action spaces")
        self.n_actions = int(self.env.action_space.n)

    def reset(self) -> List[float]:
        result = self.env.reset(seed=self.seed) if self.seed is not None else self.env.reset()
        observation = result[0] if isinstance(result, tuple) else result
        return _as_features(observation)

    def step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        outcome = self.env.step(int(action))
        if len(outcome) == 5:
            observation, reward, terminated, truncated, info = outcome
            done = bool(terminated or truncated)
        else:
            observation, reward, done, info = outcome
        return _as_features(observation), float(reward), bool(done), info
