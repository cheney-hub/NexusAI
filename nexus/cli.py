"""Command-line utilities for installed NexusAI environments."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from . import __version__
from .backends import TARGET_BACKENDS
from .core.graph import Graph
from .core.node import FunctionNode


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
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "check": cmd_check,
        "describe": cmd_describe,
        "backends": cmd_backends,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
