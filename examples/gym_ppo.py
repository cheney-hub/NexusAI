"""Train a zero-dependency MLP PPO policy on a Gymnasium environment.

Install the optional extra first: ``python -m pip install -e '.[gym]'``
Run from the repo root: ``python examples/gym_ppo.py --episodes 50``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import PPOEngine  # noqa: E402
from nexus.learning.gym_env import GymEnvAdapter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NexusAI PPOEngine + Gymnasium demo")
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--value-lr", type=float, default=0.0005)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=None, help="save JSON checkpoint here")
    args = parser.parse_args()

    env = GymEnvAdapter(args.env, seed=args.seed)
    engine = PPOEngine(
        n_actions=env.n_actions,
        lr=args.lr,
        gamma=0.99,
        lam=0.95,
        epochs=args.epochs,
        value_lr=args.value_lr,
        ent_coef=args.ent_coef,
        hidden_sizes=(args.hidden,),
        seed=args.seed,
    )
    stats = engine.learn(env, episodes=args.episodes, max_steps=args.steps)
    print(json.dumps(stats, indent=2))
    if args.out:
        print(f"checkpoint saved to {engine.save(args.out)}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
