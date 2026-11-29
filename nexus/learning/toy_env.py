"""A tiny built-in discrete environment for smoke tests and CLI demos."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple


class BanditEnv:
    """Action 0/1/2 is correct for observation -1/0/+1."""

    n_actions = 3

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.state = 0.0

    def reset(self) -> List[float]:
        self.state = float(self.rng.choice([-1.0, 0.0, 1.0]))
        return [self.state]

    def step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        reward = 1.0 if action == int(self.state) + 1 else -0.2
        self.state = 0.0
        return [self.state], reward, True, {}
