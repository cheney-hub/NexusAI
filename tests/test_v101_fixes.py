"""Post-v1.0.0 regression tests for low-risk correctness fixes."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from argparse import Namespace

from nexus import GRPO, PPO, ChunkPolicy, LocalRuntime, Policy
from nexus import Contract, FunctionInstr, Job, Plan, VLARegistry, VLAModel
from nexus.capabilities import CapabilityError, capability_report
from nexus.checkpoint import CheckpointError, JsonCheckpointStore, register_migration
from nexus.cli import _make_engine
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


if __name__ == "__main__":
    unittest.main()
