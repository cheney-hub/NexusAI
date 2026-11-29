"""v0.7 contract-first execution: sessions, chunk policy and checkpoints."""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    ChunkExecutionPolicy,
    ComposedWAM,
    FunctionActionExpert,
    FunctionFuturePredictor,
    FunctionNode,
    Graph,
    PPOEngine,
    WAMProgram,
    capability,
    capability_report,
)


def future(observation, **kwargs):
    return {"latents": observation}


def action(observation, **kwargs):
    return [[0.0, 0.0]]


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def main() -> None:
    model = ComposedWAM(FunctionFuturePredictor(future), FunctionActionExpert(action))
    model.predict({"scene": "left"}, program=WAMProgram.FDM, session="arm-left")
    model.predict({"scene": "right"}, program=WAMProgram.FDM, session="arm-right")
    left = model.predict({"scene": "?"}, program=WAMProgram.FAST, session="arm-left")
    right = model.predict({"scene": "?"}, program=WAMProgram.FAST, session="arm-right")
    print("session latents:", left.latents, right.latents)

    graph = Graph("contract")
    graph.add_node(FunctionNode(lambda value: value + 1, name="inc"))
    graph.connect("x", "inc", key="value")
    described = graph.describe(include_specs=True, include_digest=True)
    print("graph digest:", described["digest"], "inputs:", graph.node_inputs("inc", {"x": 1}))

    report = capability_report(
        adapter=model, required=(capability("wam", "latent-fast-mode"),)
    )
    print("capabilities satisfied:", report.satisfied, report.adapter)

    policy = ChunkExecutionPolicy(
        lambda obs: [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]],
        chunk_size=3,
        stale_after=None,
        fallback=lambda obs: [0.0, 0.0],
    )
    print("first decision:", policy.step({"image": 0}).to_dict())
    wait_until(lambda: policy.prefetcher.done())
    for _ in range(3):
        print("chunk decision:", policy.step({"image": 0}).to_dict())
    policy.prefetcher.close()

    engine = PPOEngine(n_actions=2, seed=3)
    engine.update([{"state": [0.0], "action": 0, "reward": 1.0}])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "engine.json"
        engine.save(path)
        restored = PPOEngine.load(path)
        print("resume state:", restored.steps, restored.episodes)


if __name__ == "__main__":
    main()
