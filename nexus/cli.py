"""Command-line utilities for installed NexusAI environments."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from . import __version__
from .backends import TARGET_BACKENDS
from .core.graph import Graph
from .core.node import FunctionNode
from .learning.ppo_engine import PPOEngine
from .learning.toy_env import BanditEnv


def _health_graph() -> Graph:
    graph = Graph("health")
    graph.add_node(FunctionNode(lambda: 40 + 2, name="self_check"))
    return graph


def cmd_check(args: argparse.Namespace) -> int:
    graph = _health_graph()
    graph.validate()
    result = graph.run()
    print(f"nexus {__version__}: OK (graph self-check -> {result['self_check']})")
    return 0


def cmd_backends(args: argparse.Namespace) -> int:
    rows = []
    for spec in TARGET_BACKENDS.values():
        rows.append(
            {
                "backend": spec.label,
                "name": spec.name,
                "category": spec.category,
                "status": spec.status,
            }
        )
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        width = max(len(row["backend"]) for row in rows)
        for row in rows:
            print(
                f"{row['backend']:<{width}}  {row['category']:<10}  {row['status']}"
            )
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    print(json.dumps(_health_graph().describe(), indent=2))
    return 0


def _resolve_env(spec: str):
    if spec == "toy":
        return BanditEnv(seed=7), 3
    if spec.startswith("gym:"):
        from .learning.gym_env import GymEnvAdapter

        env = GymEnvAdapter(spec.split(":", 1)[1], seed=7)
        return env, env.n_actions
    raise ValueError("env must be 'toy' or 'gym:<environment-id>'")


def cmd_train(args: argparse.Namespace) -> int:
    try:
        env, n_actions = _resolve_env(args.env)
    except (RuntimeError, ValueError) as exc:
        print(f"nexus train: {exc}")
        return 2

    engine = PPOEngine(
        n_actions=n_actions,
        lr=args.lr,
        gamma=args.gamma,
        epochs=args.epochs,
        minibatch_size=args.minibatch,
        seed=args.seed,
    )
    stats = engine.learn(env, episodes=args.episodes, max_steps=args.steps)
    print(json.dumps(stats, indent=2))
    if args.out:
        path = engine.save(args.out)
        print(f"checkpoint saved to {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexus", description="NexusAI runtime utilities"
    )
    parser.add_argument("--version", action="version", version=f"nexus {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="validate the installation with a smoke graph")
    subparsers.add_parser("describe", help="print a sample graph description as JSON")

    backends = subparsers.add_parser("backends", help="list target backends and status")
    backends.add_argument("--json", action="store_true", help="emit JSON")

    train = subparsers.add_parser("train", help="train a PPOEngine on an environment")
    train.add_argument("--env", default="toy", help="'toy' or 'gym:<environment-id>'")
    train.add_argument("--episodes", type=int, default=200)
    train.add_argument("--steps", type=int, default=20)
    train.add_argument("--lr", type=float, default=0.1)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--minibatch", type=int, default=0, help="0 = full batch")
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--out", default=None, help="JSON checkpoint path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "check": cmd_check,
        "describe": cmd_describe,
        "backends": cmd_backends,
        "train": cmd_train,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
