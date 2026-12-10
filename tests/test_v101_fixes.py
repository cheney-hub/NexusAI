"""Post-v1.0.0 regression tests for low-risk correctness fixes."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from argparse import Namespace

from nexus import GRPO, PPO, ChunkPolicy, LocalRuntime, Policy
from nexus import (Bind, ComposedWAM, Contract, FunctionActionExpert, FunctionFuturePredictor,
                   FunctionInstr, FunctionVLAModel, Job, Plan, Success, VLARegistry, VLAModel,
                   WAMProgram)
from nexus.capabilities import CapabilityError, capability_report, supports
from nexus.checkpoint import CheckpointError, JsonCheckpointStore, register_migration
from nexus.cli import _make_engine
from nexus.wam import RealtimePolicy
from nexus.wam.base import _accepts
from nexus.wam.chunk import AsyncPrefetcher


def _args(policy="linear", hidden=()):
    return Namespace(policy=policy, hidden=list(hidden), lr=0.01, seed=None,
                     gamma=0.99, epochs=10, minibatch=0, value_lr=0.0005,
                     normalize_advantage=True, no_normalize_advantage=False,
                     ent_coef=0.01, group_size=4, beta=0.01)


class ImportOrderTests(unittest.TestCase):
    def test_runtime_base_imports_in_clean_process(self):
        code = "import nexus.runtime.base as b; assert b.LocalRuntime"
        result = subprocess.run([sys.executable, "-B", "-c", code],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class CapabilityTests(unittest.TestCase):
    def test_bare_backend_string_is_a_name_not_characters(self):
        report = capability_report(backend="openvla",
                                   required=("vision-language-action",))
        self.assertTrue(report.satisfied)
        self.assertIn("vision-language-action", report.backend)
        self.assertNotIn("o", report.backend)

    def test_runtime_capabilities_dataclass_is_accepted(self):
        report = capability_report(adapter=LocalRuntime(),
                                   required=("runtime.sequential",))
        self.assertTrue(report.satisfied)

    def test_registered_adapter_does_not_inherit_catalogue_capabilities(self):
        class Empty(VLAModel):
            capabilities = ()

        registry = VLARegistry()
        registry.register("pi0", lambda: Empty())
        with self.assertRaises(CapabilityError):
            registry.load("pi0", require_capabilities=("rtc",), strict=True)

    def test_builtin_slot_still_advertises_catalogue_capabilities(self):
        registry = VLARegistry()
        model = registry.load("pi0", require_capabilities=("rtc",))
        self.assertEqual(model.name, "pi0")
        self.assertIn("rtc", registry.last_negotiation.backend)
        self.assertTrue(registry.last_negotiation.satisfied)

    def test_planned_backend_is_not_negotiable(self):
        report = capability_report(backend_name="rlinf",
                                   required=("distributed-training",))
        self.assertFalse(report.satisfied)
        self.assertNotIn("rlinf", supports("distributed-training"))


class CheckpointTests(unittest.TestCase):
    def test_migration_runs_on_load(self):
        register_migration("test-v101", "1",
                           lambda data: dict(data, upgraded=True))
        store = JsonCheckpointStore()
        path = os.path.join(tempfile.mkdtemp(), "migrate.json")
        store.save(path, {"format": "test-v101", "format_version": "1"})
        self.assertTrue(store.load(path).get("upgraded"))

    def test_serialisation_error_is_wrapped(self):
        store = JsonCheckpointStore()
        path = os.path.join(tempfile.mkdtemp(), "bad.json")
        with self.assertRaises(CheckpointError):
            store.save(path, {"bad": object()})

    def test_non_mapping_checkpoint_is_rejected(self):
        path = os.path.join(tempfile.mkdtemp(), "list.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump([1, 2], handle)
        with self.assertRaisesRegex(CheckpointError, "JSON object"):
            JsonCheckpointStore().load(path)

    def test_migration_must_return_a_mapping(self):
        register_migration("bad-migration-v101", "1",
                           lambda data: ["not", "a", "mapping"])
        store = JsonCheckpointStore()
        path = os.path.join(tempfile.mkdtemp(), "migrate-bad.json")
        store.save(path, {"format": "bad-migration-v101", "format_version": "1"})
        with self.assertRaisesRegex(CheckpointError, "expected a mapping"):
            store.load(path)


class ChunkPolicyTests(unittest.TestCase):
    def test_observe_feeds_step(self):
        policy = ChunkPolicy(lambda obs, **kw: [1, 2], prefetch=False)
        policy.observe(7)
        self.assertEqual(policy.step().action, 1)

    def test_failed_prefetch_is_discarded(self):
        calls = [0]

        def infer(obs, **kw):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("boom")
            return [1, 2]

        prefetcher = AsyncPrefetcher(infer)
        policy = ChunkPolicy(infer, prefetcher=prefetcher, fallback=lambda o: -1)
        policy.prefetch(0)
        deadline = time.monotonic() + 2.0
        while not prefetcher.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        policy.step()
        self.assertFalse(prefetcher.done())

    def test_sync_error_reaches_fallback(self):
        def infer(obs, **kw):
            raise RuntimeError("sync boom")

        policy = ChunkPolicy(infer, prefetch=False, fallback=lambda o: 99)
        self.assertEqual(policy.step(1).action, 99)

    def test_prefetch_forwards_kwargs(self):
        seen = {}

        def infer(obs, **kw):
            seen.update(kw)
            return [1, 2]

        prefetcher = AsyncPrefetcher(infer)
        policy = ChunkPolicy(infer, prefetcher=prefetcher)
        policy.prefetch(0, instruction="go")
        deadline = time.monotonic() + 2.0
        while not prefetcher.done() and time.monotonic() < deadline:
            time.sleep(0.005)
        policy.step()
        self.assertEqual(seen.get("instruction"), "go")


class LearningCheckpointTests(unittest.TestCase):
    def test_ppo_mc_critic_mode_is_preserved(self):
        directory = tempfile.mkdtemp()
        engine = PPO(n_actions=3, advantage="mc")
        self.assertFalse(engine._use_critic)
        path = os.path.join(directory, "ppo.json")
        engine.save(path)
        restored = Policy.load(path)
        self.assertFalse(restored._use_critic)

    def test_grpo_mlp_weights_are_preserved(self):
        directory = tempfile.mkdtemp()
        engine = GRPO(n_actions=3, hidden_sizes=(8,))
        engine.probs([1.0, 0.5])
        path = os.path.join(directory, "grpo.json")
        engine.save(path)
        restored = Policy.load(path)
        self.assertIsNotNone(restored._mlp)
        self.assertEqual(restored._mlp.state_dict(), engine._mlp.state_dict())


class CLITests(unittest.TestCase):
    def test_policy_selection(self):
        cases = [
            ("ppo", "linear", (), "linear"),
            ("ppo", "mlp", (), "mlp"),
            ("grpo", "linear", (), "linear"),
            ("grpo", "mlp", (16,), "mlp"),
        ]
        for algo, policy, hidden, expected in cases:
            with self.subTest(algo=algo, policy=policy, hidden=hidden):
                engine = _make_engine(algo, 3, _args(policy, hidden))
                self.assertEqual(engine.policy_type, expected)

    def test_grpo_hidden_sizes_are_honoured(self):
        engine = _make_engine("grpo", 3, _args("mlp", (16,)))
        self.assertEqual(engine.hidden_sizes, (16,))

    def test_linear_policy_ignores_hidden(self):
        engine = _make_engine("ppo", 3, _args("linear", (8, 4)))
        self.assertEqual(engine.policy_type, "linear")
        self.assertEqual(engine.hidden_sizes, ())
        grpo = _make_engine("grpo", 3, _args("linear", (8,)))
        self.assertEqual(grpo.policy_type, "linear")
        self.assertEqual(grpo.hidden_sizes, ())


class PlanOutputTests(unittest.TestCase):
    def test_fresh_outputs_keep_python_types(self):
        contract = Contract("types")
        plan = Plan.sequence("types", [FunctionInstr(lambda value: (1, 2), name="pair")],
                             contract=contract)
        result = Job("types", contract, plan=plan).run(0)
        self.assertIsInstance(next(iter(result.outputs.values())), tuple)

    def test_checkpoint_flattens_without_losing_live_output(self):
        class Box:
            def __init__(self, value):
                self.value = value

        contract = Contract("box")
        plan = Plan.sequence("box", [FunctionInstr(lambda value: Box(2), name="mk")],
                             contract=contract)
        path = os.path.join(tempfile.mkdtemp(), "plan.json")
        result = Job("box", contract, plan=plan).run(0, checkpoint=path)
        self.assertIsInstance(next(iter(result.outputs.values())), Box)
        stored = JsonCheckpointStore().load(path)
        self.assertIsInstance(next(iter(stored["outputs"].values())), str)


class WAMSignatureTests(unittest.TestCase):
    def test_positional_obs_with_kwargs(self):
        self.assertFalse(_accepts(lambda obs, **kw: None, "observation"))
        self.assertTrue(_accepts(lambda **kw: None, "observation"))
        self.assertTrue(_accepts(lambda observation, **kw: None, "observation"))

    def test_observation_only_action_expert(self):
        expert = FunctionActionExpert(lambda observation: [[1.0]])
        self.assertEqual(expert.predict_actions({"image": 1}), [[1.0]])

    def test_progressive_steps_do_not_leak_into_observation_only_adapters(self):
        wam = ComposedWAM(
            FunctionFuturePredictor(lambda observation: {"latents": [1.0]}),
            FunctionActionExpert(lambda observation: [[0.5]]),
            progressive_steps=(2, 4),
        )
        prediction = wam.predict({"image": [[0]]}, program=WAMProgram.JOINT)
        self.assertEqual(prediction.actions, [[0.5]])
        self.assertEqual(prediction.metadata["progressive_steps"], [2, 4])

    def test_action_expert_receives_future_and_latents_when_declared(self):
        seen = {}

        def action(observation, future=None, latents=None):
            seen.update(future=future, latents=latents)
            return [[1.0]]

        expert = FunctionActionExpert(action)
        expert.predict_actions({"image": 1}, future={"latents": [2.0]},
                               latents=[3.0])
        self.assertEqual(seen, {"future": {"latents": [2.0]}, "latents": [3.0]})


class PlanSemanticsTests(unittest.TestCase):
    def _contract(self):
        return Contract("c", inputs={"value": "int"}, outputs={"value": "int"})

    def _pair(self, failing):
        contract = self._contract()

        def ok(value):
            return value + 1

        def bad(value):
            raise RuntimeError("boom")

        left = Job("left", contract, plan=Plan.sequence(
            "left", [FunctionInstr(ok, contract=contract, name="left")],
            contract=contract))
        right_fn = bad if failing else ok
        right = Job("right", contract, plan=Plan.sequence(
            "right", [FunctionInstr(right_fn, contract=contract, name="right")],
            contract=contract))
        return left, right

    def test_parallel_any_reaches_join_on_child_failure(self):
        left, right = self._pair(failing=True)
        job = Job.parallel("goal", self._contract(), (left, right),
                           success=Success.any())
        result = job.run(1)
        self.assertTrue(result.ok)
        self.assertFalse(result.results["right"].ok)
        self.assertTrue(result.results["left"].ok)

    def test_parallel_quorum_reaches_join_on_child_failure(self):
        left, right = self._pair(failing=True)
        job = Job.parallel("goal", self._contract(), (left, right),
                           success=Success.quorum(1))
        self.assertTrue(job.run(1).ok)

    def test_parallel_all_reports_failure_without_raising(self):
        left, right = self._pair(failing=True)
        job = Job.parallel("goal", self._contract(), (left, right),
                           success=Success.all())
        self.assertFalse(job.run(1).ok)

    def test_instruction_parallel_join_captures_failure(self):
        contract = self._contract()

        def ok(value):
            return value + 1

        def bad(value):
            raise RuntimeError("boom")

        for policy in (Success.any(), Success.quorum(1), Success.all()):
            with self.subTest(policy=policy.policy):
                plan = Plan.parallel(
                    "p", (FunctionInstr(ok, contract=contract, name="ok"),
                          FunctionInstr(bad, contract=contract, name="bad")),
                    join=policy, contract=contract)
                expected = policy.policy != Success.ALL
                self.assertEqual(Job("p", contract, plan=plan).run(1).ok,
                                 expected)

    def test_failed_child_is_retried_on_resume(self):
        contract = self._contract()
        calls = [0]

        def flaky(value):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("boom")
            return value + 1

        stable = Job("stable", contract, plan=Plan.sequence(
            "stable", [FunctionInstr(lambda value: value + 1,
                                     contract=contract, name="stable")],
            contract=contract))
        flaky_job = Job("flaky", contract, plan=Plan.sequence(
            "flaky", [FunctionInstr(flaky, contract=contract, name="flaky")],
            contract=contract))
        goal = Job.parallel("goal", contract, (stable, flaky_job),
                            success=Success.all())
        path = os.path.join(tempfile.mkdtemp(), "goal.json")
        self.assertFalse(goal.run(1, checkpoint=path).ok)
        resumed = goal.run(1, checkpoint=path, resume=True)
        self.assertTrue(resumed.ok)
        self.assertEqual(calls[0], 2)

    def test_explicit_bind_edge_is_not_overwritten_by_value_edge(self):
        contract = Contract("x", inputs={"x": "int"}, outputs={"x": "int"})
        left = Job("a", contract, plan=Plan.sequence(
            "a", [FunctionInstr(lambda data: {"x": data["x"] + 1},
                                contract=contract, name="a")], contract=contract))
        right = Job("b", contract, plan=Plan.sequence(
            "b", [FunctionInstr(lambda data: {"x": data["x"] * 2},
                                contract=contract, name="b")], contract=contract))
        goal = Job("g", contract, children=(left, right),
                   edges=(Bind(source="value", target="b", key="x"),),
                   success=Success.any())
        result = goal.run(3)
        self.assertTrue(result.ok)
        self.assertEqual(result.results["b"].value, {"x": 6})
        self.assertEqual(
            [edge for edge in goal.compile().describe()["edges"]
             if edge["to"] == "b"],
            [{"from": "value", "to": "b", "key": "x"}])


class LearningReturnTests(unittest.TestCase):
    def test_mc_returns_stop_at_episode_boundary(self):
        policy = Policy(n_actions=2, advantage="mc", gamma=0.9, seed=1)
        transitions = [((0.1,), 0, 0.5, 2.0), ((0.2,), 0, 0.5, 1.0)]
        _, returns = policy._flat_advantages(
            transitions, [(0.1,), (0.2,)], [True, True])
        self.assertEqual(returns, [2.0, 1.0])


class VLAChunkTests(unittest.TestCase):
    def test_infer_chunk_drops_unsupported_kwargs(self):
        model = FunctionVLAModel(lambda observation: [1.0])
        chunk = model.infer_chunk({"image": 1}, timeout=0.1)
        self.assertEqual(chunk.next(), [1.0])


class ChunkResetTests(unittest.TestCase):
    def test_reset_clears_last_action(self):
        policy = ChunkPolicy(lambda obs: [[9.0]], prefetch=False)
        policy.step({"image": 1})
        policy.infer = None
        policy.reset()
        self.assertIsNone(policy.step({"image": 1}).action)

    def test_prefetcher_rejects_multiple_workers(self):
        with self.assertRaises(ValueError):
            AsyncPrefetcher(workers=4)

    def test_realtime_policy_rejects_zero_workers(self):
        with self.assertRaises(ValueError):
            RealtimePolicy(lambda obs: obs, workers=0)


if __name__ == "__main__":
    unittest.main()
