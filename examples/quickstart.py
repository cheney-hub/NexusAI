"""Run from the repo root: python examples/quickstart.py"""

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
    Trainer,
    VLARegistry,
)


class Bandit:
    """Toy environment: action 0/1/2 is correct for observation -1/0/+1."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.state = 0.0

    def reset(self) -> list[float]:
        self.state = self.rng.choice([-1.0, 0.0, 1.0])
        return [self.state]

    def step(self, action: int) -> tuple[list[float], float, bool, dict]:
        reward = 1.0 if action == int(self.state) + 1 else -0.2
        self.state = 0.0
        return [self.state], reward, True, {}


def demo_graph() -> None:
    graph = Graph("arithmetic")
    graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
    graph.add_node(FunctionNode(lambda inc: inc * 10, name="scale"))
    graph.connect("x", "inc", key="x")
    graph.connect("inc", "scale", key="inc")
    print("graph.run():", graph.run({"x": 2}))


def demo_trainer() -> None:
    trainer = Trainer(lr=0.05, epochs=300)
    result = trainer.fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])
    print(
        f"trainer.fit(): mse {result['history'][0]:.4f} -> {result['history'][-1]:.6f}"
    )
    print("  predict([5]):", round(trainer.predict([5])[0], 3))


def demo_ppo() -> None:
    ppo = PPO(n_actions=3, lr=0.2, epochs=4, seed=7)
    states = [[-1.0], [0.0], [1.0]]

    def accuracy() -> float:
        hits = sum(ppo.act(state, greedy=True) == int(state[0]) + 1 for state in states)
        return hits / len(states)

    before = accuracy()
    stats = ppo.learn(Bandit(seed=7), episodes=200, max_steps=1)
    print(f"ppo.learn(): greedy accuracy {before:.0%} -> {accuracy():.0%}")
    print("  stats:", stats)


def demo_vla() -> None:
    vla = VLARegistry()

    @vla.register("toy-vla")
    def make_model(offset: int):
        return FunctionVLAModel(lambda x: x + offset, name="toy-vla")

    graph = Graph("vla-policy")
    graph.add_node(
        FunctionNode(lambda observation: vla.load("toy-vla", offset=2).infer(observation), name="policy")
    )
    graph.connect("observation", "policy", key="observation")
    print("vla registry:", vla.list())
    print("graph.run() with VLA policy:", graph.run({"observation": 3}))


if __name__ == "__main__":
    demo_graph()
    demo_trainer()
    demo_ppo()
    demo_vla()
