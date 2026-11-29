"""v0.7 contract-first architecture additions (stdlib only, additive)."""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from nexus import (
    CapabilityError,
    ChunkExecutionPolicy,
    ComposedWAM,
    FunctionNode,
    FunctionFuturePredictor,
    Graph,
    HTTPVLAModel,
    PPOEngine,
    TemporalEnsembler,
    VLARegistry,
    WAMProgram,
    capability,
    negotiate,
    runtimes,
)
from nexus.checkpoint import JsonCheckpointStore
from nexus.state import InMemoryStateStore, normalize_session
from nexus.wam import AsyncPrefetcher
from nexus.wam.core import FunctionActionExpert


class LatentFuture(FunctionFuturePredictor):
    def predict_future(self, observation, **kwargs):
        return {"latents": observation}


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class StateAndSessionTests(unittest.TestCase):
    def test_composed_wam_latents_are_session_scoped(self):
        model = ComposedWAM(
            future=LatentFuture(lambda observation, **kwargs: {"latents": observation}),
            action=FunctionActionExpert(lambda observation, **kwargs: [1]),
        )
        model.predict({"scene": "left"}, program=WAMProgram.FDM, session="robot-a")
        model.predict({"scene": "right"}, program=WAMProgram.FDM, session="robot-b")
        fast_a = model.predict(
            {"scene": "ignored"}, program=WAMProgram.FAST, session="robot-a"
        )
        fast_b = model.predict(
            {"scene": "ignored"}, program=WAMProgram.FAST, session="robot-b"
        )
        self.assertEqual(fast_a.latents, {"scene": "left"})
        self.assertEqual(fast_b.latents, {"scene": "right"})
        self.assertEqual(fast_a.metadata["session"], "robot-a")

        model.reset("robot-a")
        empty = model.predict(
            {"scene": "ignored"}, program=WAMProgram.FAST, session="robot-a"
        )
        self.assertTrue(empty.metadata["latent_fallback"])
        self.assertIsNone(empty.latents)

    def test_state_store_and_snapshot_round_trip(self):
        store = InMemoryStateStore()
        store.set("a", "latents", [1, 2])
        store.set("b", "latents", [3])
        self.assertEqual(store.get("a", "latents"), [1, 2])
        self.assertIsNone(store.get("missing", "latents"))
        restored = InMemoryStateStore()
        restored.load_state_dict(store.state_dict())
        self.assertEqual(restored.get("b", "latents"), [3])
        self.assertEqual(normalize_session(None), "default")

    def test_custom_program_is_extensible(self):
        name = WAMProgram.register("external-video")
        self.assertTrue(WAMProgram.is_valid(name))
        self.assertIn(name, WAMProgram.ALL)


class ChunkExecutionTests(unittest.TestCase):
    def test_policy_commits_chunk_then_requests_next(self):
        calls = []
        started = threading.Event()
        release = threading.Event()

        def infer(observation):
            calls.append(observation)
            started.set()
            release.wait(2)
            return [observation, observation + 1, observation + 2]

        policy = ChunkExecutionPolicy(
            infer, chunk_size=3, stale_after=None, fallback=lambda obs: "fallback"
        )
        first = policy.step(0)
        self.assertTrue(started.wait(2))
        self.assertTrue(first.fallback)  # inference is still in flight
        release.set()
        self.assertTrue(wait_until(lambda: policy.prefetcher.done()))
        decision = policy.step(0)
        self.assertEqual(decision.action, 0)
        self.assertEqual(decision.committed, 1)
        self.assertEqual(policy.step(0).action, 1)
        self.assertEqual(policy.step(0).action, 2)
        # Queue exhausted: a new chunk is requested rather than reusing the old one.
        policy.step(1)
        self.assertTrue(wait_until(lambda: policy.prefetcher.done()))
        self.assertEqual(policy.step(1).action, 1)
        self.assertGreaterEqual(len(calls), 2)
        policy.prefetcher.close()

    def test_prefetch_never_overwrites_unconsumed_result(self):
        started = threading.Event()

        def infer(observation):
            started.set()
            return [observation]

        prefetcher = AsyncPrefetcher(infer)
        prefetcher.submit(1)
        self.assertTrue(wait_until(lambda: prefetcher.done()))
        with self.assertRaises(RuntimeError):
            prefetcher.submit(2)
        self.assertEqual(prefetcher.take(), [1])
        prefetcher.submit(2)
        self.assertTrue(wait_until(lambda: prefetcher.done()))
        self.assertEqual(prefetcher.take(), [2])
        self.assertEqual(prefetcher.stats()["consumed"], 2)
        prefetcher.close()

    def test_temporal_ensembler_reports_gaps_and_restores_state(self):
        ensembler = TemporalEnsembler(decay=0.5)
        ensembler.add([[1], [2], [3], [4]], start=2)
        self.assertEqual(ensembler.pending(), 6)
        self.assertEqual(ensembler.coverage(), 0)
        self.assertTrue(ensembler.has_gap())
        self.assertIsNone(ensembler.try_next())
        self.assertEqual(ensembler.next_batch(3), [])

        ensembler.reset()
        ensembler.add([[5], [6], [7]])
        values = ensembler.next_batch(2)
        self.assertEqual(len(values), 2)
        snapshot = ensembler.state_dict()
        restored = TemporalEnsembler()
        restored.load_state_dict(snapshot)
        self.assertEqual(restored.state_dict(), snapshot)


class CapabilityTests(unittest.TestCase):
    def test_load_can_require_capabilities(self):
        registry = VLARegistry()
        with self.assertRaises(CapabilityError):
            registry.load("openvla", require_capabilities=("test-missing",))
        model = registry.load("openvla")
        report = negotiate(
            adapter=model, backend_name="openvla", required=("test-missing",), strict=False
        )
        self.assertIn("test-missing", report.missing)
        self.assertEqual(registry.last_negotiation.protocol_version, "nexus-capabilities-v1")

    def test_http_model_does_not_overclaim_chunking(self):
        model = HTTPVLAModel("http://localhost:8000/infer")
        self.assertNotIn("action-chunk", model.capabilities)
        chunked = HTTPVLAModel("http://localhost:8000/infer", chunked=True)
        self.assertIn("action-chunk", chunked.capabilities)
        self.assertEqual(capability("wam", "fast_mode"), "wam.fast_mode")


class RuntimeProtocolTests(unittest.TestCase):
    def test_graph_exposes_public_input_resolution_and_specs(self):
        graph = Graph("protocol")
        graph.add_node(FunctionNode(lambda value: value + 1, name="inc"))
        graph.connect("x", "inc", key="value")
        self.assertEqual(graph.node_inputs("inc", {"x": 4}), {"value": 4})
        with self.assertRaises(KeyError):
            graph.node_inputs("missing", {})
        described = graph.describe(include_specs=True, include_digest=True)
        self.assertIn("specs", described)
        self.assertEqual(len(described["digest"]), 16)
        self.assertEqual(graph.run({"x": 4})["inc"], 5)

    def test_cluster_runtime_delegates_to_registered_backend(self):
        call = {}

        def factory(workers=None):
            class External:
                name = "external"
                capabilities = ("runtime.distributed",)

                def execute_graph(self, graph, inputs, ctx, execute_node):
                    call["inputs"] = dict(inputs)
                    return {"external": "ok"}

            return External()

        runtimes.register("test-external", factory)
        runtime = runtimes.create("test-external")
        graph = Graph("external")
        self.assertEqual(
            runtime.execute_graph(graph, {"seed": 1}, None, lambda *args: None),
            {"external": "ok"},
        )
        self.assertEqual(call["inputs"], {"seed": 1})


class CheckpointTests(unittest.TestCase):
    def test_engine_checkpoint_carries_rng_and_counters(self):
        engine = PPOEngine(n_actions=3, lr=0.1, epochs=1, seed=11)
        experience = [{"state": [0.0], "action": 1, "reward": 1.0}]
        engine.update(experience)
        self.assertEqual(engine.steps, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ckpt" / "engine.json"
            engine.save(path)
            restored = PPOEngine.load(path)
        self.assertEqual(restored.steps, engine.steps)
        self.assertEqual(restored.rng_state(), engine.rng_state())
        self.assertEqual(
            sorted(path.parent.glob("*.tmp")), []
        )

    def test_legacy_checkpoint_still_loads(self):
        engine = PPOEngine(n_actions=2, seed=2)
        legacy = dict(engine.state_dict())
        legacy.pop("checkpoint_version", None)
        legacy.pop("rng_state", None)
        legacy.pop("training_state", None)
        store = JsonCheckpointStore()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            store.save(path, legacy)
            restored = PPOEngine.load(path)
        self.assertEqual(restored.steps, 0)
        self.assertEqual(restored.episodes, 0)


if __name__ == "__main__":
    unittest.main()
