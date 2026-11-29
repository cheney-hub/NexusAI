"""Train a small GRPO policy on the built-in toy environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import BanditEnv, GRPO  # noqa: E402


def main() -> None:
    engine = GRPO(n_actions=3, group_size=4, lr=0.02, epochs=2, seed=7)
    stats = engine.learn(BanditEnv(seed=7), episodes=20, max_steps=1)
    print("GRPO stats:", stats)
    print("greedy action for observation [1.0]:", engine.act([1.0], greedy=True))


if __name__ == "__main__":
    main()
