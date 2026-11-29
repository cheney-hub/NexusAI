"""End-to-end: a graph collects transitions and trains a VLA policy.

Run from the repo root: python examples/pipeline.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    FunctionNode,
    FunctionVLAModel,
    Graph,
    PPO,
    VLARegistry,
)


class ToyEnv:
    """Action 0/1/2 is correct for observation -1/0/+1."""

    def __init__(self, seed: int = 3) -> None:
        self.rng = random.Random(seed)
        self.state = 0.0

    def reset(self) -> list[float]:
        self.state = float(self.rng.choice([-1.0, 0.0, 1.0]))
        return [self.state]

    def step(self, action: int) -> tuple[list[float], float, bool, dict]:
        reward = 1.0 if action == int(self.state) + 1 else -0.2
        self.state = 0.0
        return [self.state], reward, True, {}


def build_pipeline(env: ToyEnv, ppo: PPO, vla: VLARegistry) -> Graph:
    @vla.register("pipeline-policy")
    def make_policy() -> FunctionVLAModel:
        return FunctionVLAModel(lambda observation: ppo.act(observation), name="pipeline-policy")

    graph = Graph("train-step")
    graph.add_node(FunctionNode(lambda: env.reset(), name="reset"))
    graph.add_node(
        FunctionNode(
            lambda state: vla.load("pipeline-policy").infer(state), name="policy"
        )
    )
    graph.add_node(FunctionNode(lambda action: env.step(action), name="env_step"))
    graph.add_node(
        FunctionNode(
            lambda state, action, env_step: ppo.update(
                [{"state": state, "action": action, "reward": env_step[1]}]
            ),
            name="update",
        )
    )

    graph.connect("reset", "policy", key="state")
    graph.connect("policy", "env_step", key="action")
    graph.connect("reset", "update", key="state")
    graph.connect("policy", "update", key="action")
    graph.connect("env_step", "update", key="env_step")
    return graph


def main() -> None:
    env = ToyEnv(seed=3)
    ppo = PPO(n_actions=3, lr=0.2, epochs=2, seed=3)
    vla = VLARegistry()
    graph = build_pipeline(env, ppo, vla)

    graph.validate()
    print("pipeline order:", graph.describe()["order"])

    for _ in range(120):
        graph.run()

    states = [[-1.0], [0.0], [1.0]]
    accuracy = sum(
        ppo.act(state, greedy=True) == int(state[0]) + 1 for state in states
    ) / len(states)
    print(f"greedy accuracy after 120 graph-driven steps: {accuracy:.0%}")


if __name__ == "__main__":
    main()
