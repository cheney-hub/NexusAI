"""Parallel graph levels and RLinf-style rollout workers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    BanditEnv,
    ClusterRuntime,
    FunctionNode,
    Graph,
    ParallelRollout,
    PPOEngine,
)


def main() -> None:
    graph = Graph("parallel")
    graph.add_node(FunctionNode(lambda: 1, name="left"))
    graph.add_node(FunctionNode(lambda: 2, name="right"))
    graph.add_node(FunctionNode(lambda left, right: left + right, name="sum"))
    graph.connect("left", "sum")
    graph.connect("right", "sum")
    print("levels:", graph.levels())
    print("result:", graph.run(runtime=ClusterRuntime(workers=2)))

    policy = PPOEngine(n_actions=3, seed=7)
    collector = ParallelRollout(
        lambda seed=None: BanditEnv(seed=seed), policy, workers=2, seed=7
    )
    batch = collector.collect(episodes=8, max_steps=1)
    print("rollout stats:", batch.stats())


if __name__ == "__main__":
    main()
