"""Command-line utilities for installed NexusAI environments."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional, Sequence

from . import __version__
from .backends import TARGET_BACKENDS
from .core.graph import Graph
from .core.node import FunctionNode
from .learning.grpo import GRPO
from .learning.ppo_engine import PPOEngine
from .learning.toy_env import BanditEnv
from .plan import (
    Action,
    Behavior,
    Contract,
    FunctionInstruction,
    Goal,
    GoalSuccess,
    Task,
)
from .vla.registry import VLARegistry
from .wam import (
    ComposedWAM,
    FunctionActionExpert,
    FunctionFuturePredictor,
    WAMProgram,
    WAMRegistry,
)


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
        if args.category and spec.category != args.category:
            continue
        if args.capability and args.capability not in spec.capabilities:
            continue
        rows.append(
            {
                "backend": spec.label,
                "name": spec.name,
                "category": spec.category,
                "status": spec.status,
                "capabilities": list(spec.capabilities),
                "programs": list(spec.programs),
            }
        )
    if args.json:
        print(json.dumps(rows, ensure_ascii=True, indent=2))
    else:
        width = max((len(row["backend"]) for row in rows), default=8)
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

    if args.policy == "mlp":
        hidden_sizes = tuple(args.hidden) or (32,)
    else:
        hidden_sizes = ()
    engine = PPOEngine(
        n_actions=n_actions,
        lr=args.lr,
        gamma=args.gamma,
        epochs=args.epochs,
        minibatch_size=args.minibatch,
        value_lr=args.value_lr,
        normalize_advantage=not args.no_normalize_advantage,
        ent_coef=args.ent_coef,
        hidden_sizes=hidden_sizes,
        seed=args.seed,
    )
    stats = engine.learn(env, episodes=args.episodes, max_steps=args.steps)
    print(json.dumps(stats, indent=2))
    if args.out:
        path = engine.save(args.out)
        print(f"checkpoint saved to {path}")
    return 0


def _demo_wam(program: str) -> Dict[str, Any]:
    future = FunctionFuturePredictor(
        lambda observation, **kwargs: {
            "frame": " imagined " if not kwargs.get("previous") else "refined",
            "denoise_steps": kwargs.get("denoise_steps"),
            "latents": [1.0, 0.5],
        }
    )
    action = FunctionActionExpert(
        lambda observation, future=None, latents=None, **kwargs: [
            [1.0, 0.0] if future is None else [0.8, 0.2]
        ]
    )
    model = ComposedWAM(future, action, progressive_steps=(2, 4))
    return model.predict({"image": [[0]]}, program=program).to_dict()


def cmd_wam(args: argparse.Namespace) -> int:
    if args.list_programs:
        print(json.dumps(list(WAMProgram.ALL), indent=2))
        return 0
    if args.slots:
        print(json.dumps(WAMRegistry().list(), indent=2))
        return 0

    local = WAMRegistry()
    if args.discover_plugins:
        registered, errors = local.discover_plugins()
    else:
        registered, errors = [], local.plugin_errors
    result: Dict[str, Any] = {
        "programs": list(WAMProgram.ALL),
        "slots": local.list(),
        "discovered_plugins": registered,
        "plugin_errors": errors,
    }
    if args.demo:
        result["demo"] = _demo_wam(args.program)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_plugins(args: argparse.Namespace) -> int:
    vla = VLARegistry()
    wam = WAMRegistry()
    vla_registered, vla_errors = vla.discover_plugins()
    wam_registered, wam_errors = wam.discover_plugins()
    print(
        json.dumps(
            {
                "groups": ["nexus.vla", "nexus.wam"],
                "registered": {"nexus.vla": vla_registered, "nexus.wam": wam_registered},
                "errors": {
                    "nexus.vla": vla.plugin_errors + vla_errors,
                    "nexus.wam": wam.plugin_errors + wam_errors,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_grpo(args: argparse.Namespace) -> int:
    try:
        env, n_actions = _resolve_env(args.env)
    except (RuntimeError, ValueError) as exc:
        print(f"nexus grpo: {exc}")
        return 2
    engine = GRPO(
        n_actions=n_actions,
        lr=args.lr,
        group_size=args.group_size,
        beta=args.beta,
        seed=args.seed,
    )
    stats = engine.learn(env, episodes=args.episodes, max_steps=args.steps)
    print(json.dumps(stats, indent=2))
    if args.out:
        path = engine.save(args.out)
        print(f"checkpoint saved to {path}")
    return 0


def _demo_plan():
    contract = Contract(
        "cli-plan", inputs={"value": "int"}, outputs={"value": "int"}
    )
    first = FunctionInstruction(
        lambda value: {"value": value + 1}, contract=contract, name="inc"
    )
    second = FunctionInstruction(
        lambda value: {"value": value * 2}, contract=contract, name="double"
    )
    behavior = Behavior.sequence(
        "cli", (Action.sequence("inc-double", (first, second)),), contract=contract
    )
    task = Task("cli-plan", contract, behavior)
    compiled = task.compile()
    result = task.run(1, session="cli-demo")
    return {"description": compiled.describe(), "result": result.to_dict()}


def cmd_plan(args: argparse.Namespace) -> int:
    payload = _demo_plan()
    if args.describe:
        print(json.dumps(payload["description"], indent=2, ensure_ascii=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _demo_goal():
    contract = Contract(
        "cli-goal", inputs={"value": "int"}, outputs={"value": "int"}
    )

    def make_task(name, fn):
        step = FunctionInstruction(fn, contract=contract, name=name)
        return Task(name, contract, Behavior.sequence(name, (step,), contract=contract))

    goal = Goal.parallel(
        "cli-goal",
        contract,
        (
            make_task("inc", lambda value: {"value": value + 1}),
            make_task("double", lambda value: {"value": value * 2}),
        ),
        success=GoalSuccess.all(),
    )
    compiled = goal.compile()
    result = goal.run(1, session="cli-goal-demo")
    return {"description": compiled.describe(), "result": result.to_dict()}


def cmd_goal(args: argparse.Namespace) -> int:
    payload = _demo_goal()
    if args.describe:
        print(json.dumps(payload["description"], indent=2, ensure_ascii=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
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
    backends.add_argument("--category", default=None, help="filter by backend category")
    backends.add_argument("--capability", default=None, help="filter by advertised capability")

    wam = subparsers.add_parser("wam", help="inspect WAM programs and adapters")
    wam.add_argument("--list-programs", action="store_true", help="list interaction programs")
    wam.add_argument("--slots", action="store_true", help="list built-in WAM adapter slots")
    wam.add_argument("--demo", action="store_true", help="run a composed WAM smoke prediction")
    wam.add_argument(
        "--program",
        default=WAMProgram.JOINT,
        choices=list(WAMProgram.ALL),
        help="program to use with --demo",
    )
    wam.add_argument("--discover-plugins", action="store_true", help="load entry-point plugins")

    subparsers.add_parser("plugins", help="discover installed VLA and WAM plugins")

    plan = subparsers.add_parser("plan", help="inspect the v0.8 semantic plan layer")
    plan.add_argument(
        "--describe", action="store_true", help="only print the compiled graph description"
    )

    goal = subparsers.add_parser("goal", help="inspect the v0.8.1 goal layer")
    goal.add_argument(
        "--describe", action="store_true", help="only print the compiled graph description"
    )

    grpo = subparsers.add_parser("grpo", help="train a GRPO policy on an environment")
    grpo.add_argument("--env", default="toy", help="'toy' or 'gym:<environment-id>'")
    grpo.add_argument("--episodes", type=int, default=20)
    grpo.add_argument("--steps", type=int, default=5)
    grpo.add_argument("--group-size", type=int, default=4)
    grpo.add_argument("--beta", type=float, default=0.01)
    grpo.add_argument("--lr", type=float, default=0.01)
    grpo.add_argument("--seed", type=int, default=None)
    grpo.add_argument("--out", default=None, help="JSON checkpoint path")

    train = subparsers.add_parser("train", help="train a PPOEngine on an environment")
    train.add_argument("--env", default="toy", help="'toy' or 'gym:<environment-id>'")
    train.add_argument("--episodes", type=int, default=200)
    train.add_argument("--steps", type=int, default=20)
    train.add_argument("--lr", type=float, default=0.01)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--value-lr", type=float, default=0.0005)
    train.add_argument("--ent-coef", type=float, default=0.01)
    train.add_argument("--minibatch", type=int, default=0, help="0 = full batch")
    train.add_argument("--policy", choices=("linear", "mlp"), default="linear")
    train.add_argument(
        "--hidden",
        type=int,
        action="append",
        default=[],
        help="hidden units per layer; repeat for multiple layers (used with --policy mlp)",
    )
    train.add_argument(
        "--no-normalize-advantage",
        action="store_true",
        help="disable per-minibatch advantage normalization",
    )
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--out", default=None, help="JSON checkpoint path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "check": cmd_check,
        "describe": cmd_describe,
        "backends": cmd_backends,
        "wam": cmd_wam,
        "plugins": cmd_plugins,
        "plan": cmd_plan,
        "goal": cmd_goal,
        "grpo": cmd_grpo,
        "train": cmd_train,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
