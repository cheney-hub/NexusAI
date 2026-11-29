import unittest
from unittest import mock

from nexus import (
    ComposedWAM,
    FunctionActionExpert,
    FunctionFuturePredictor,
    FunctionWAMModel,
    RealtimePolicy,
    TemporalEnsembler,
    WAMAdapterSlot,
    WAMProgram,
    WAMRegistry,
    wam_slots,
)
from nexus.wam import AsyncPrefetcher, actions_as_list


def future_fn(observation, *, denoise_steps=None, previous=None, **kwargs):
    return {
        "steps": denoise_steps,
        "previous": previous,
        "latents": [1.0, 0.0],
    }


def action_fn(observation, *, future=None, latents=None, **kwargs):
    return [[0.5, 0.5] if future is not None else [1.0, 0.0]]


def composed() -> ComposedWAM:
    return ComposedWAM(
        FunctionFuturePredictor(future_fn),
        FunctionActionExpert(action_fn),
        progressive_steps=(2, 4),
    )


class WAMRegistryTests(unittest.TestCase):
    def test_builtin_slots_are_discoverable_but_not_implemented(self):
        local = WAMRegistry()
        self.assertEqual(local.list(), sorted(wam_slots()))
        model = local.load("openwam")
        self.assertIsInstance(model, WAMAdapterSlot)
        self.assertTrue(local.is_slot("openwam"))
        with self.assertRaisesRegex(NotImplementedError, "adapter slot"):
            model.predict({"image": None})

    def test_plugin_entry_points_are_discoverable(self):
        class FakeEntryPoint:
            name = "demo-wam"

            def load(self):
                return lambda: FunctionWAMModel(lambda obs: [[1, 2]], name="demo")

        with mock.patch("nexus.plugins.iter_entry_points", return_value=[FakeEntryPoint()]):
            local = WAMRegistry(load_plugins=True)
        self.assertIn("demo-wam", local.list())
        self.assertFalse(local.is_slot("demo-wam"))
        self.assertEqual(local.load("demo-wam").infer({"image": 1}), [1, 2])


class ComposedWAMTests(unittest.TestCase):
    def test_action_normalization_distinguishes_vectors_and_chunks(self):
        self.assertEqual(actions_as_list([0.1, 0.2]), [[0.1, 0.2]])
        self.assertEqual(actions_as_list([[1, 2], [3, 4]]), [[1, 2], [3, 4]])
        self.assertEqual(actions_as_list({"actions": [[1, 2]]}), [[1, 2]])

    def test_all_programs_are_structurally_executable(self):
        model = composed()
        for program in WAMProgram.ALL:
            prediction = model.predict({"image": [[0]]}, program=program)
            self.assertEqual(prediction.metadata["program"], program)
            if program == WAMProgram.FDM:
                self.assertFalse(prediction.has_actions)
                self.assertTrue(prediction.has_future)
            elif program == WAMProgram.FAST:
                self.assertEqual(prediction.actions, [[1.0, 0.0]])
                self.assertTrue(prediction.metadata["fast_mode"])
            else:
                self.assertTrue(prediction.has_actions)

    def test_progressive_prediction_refines_latents(self):
        prediction = composed().predict({"image": 1}, program=WAMProgram.JOINT)
        self.assertEqual(prediction.future["steps"], 4)
        self.assertEqual(prediction.future["previous"]["steps"], 2)
        self.assertEqual(prediction.latents, [1.0, 0.0])
        self.assertEqual(prediction.metadata["progressive_steps"], [2, 4])

    def test_fast_mode_can_be_the_default_program(self):
        model = ComposedWAM(action=FunctionActionExpert(action_fn), fast_mode=True)
        prediction = model.predict({"image": 1})
        self.assertEqual(prediction.metadata["program"], WAMProgram.FAST)

    def test_unknown_or_disabled_program_is_rejected(self):
        with self.assertRaises(ValueError):
            composed().predict({"image": 1}, program="not-a-program")
        model = ComposedWAM(action=FunctionActionExpert(action_fn), programs=("idm",))
        with self.assertRaises(ValueError):
            model.predict({"image": 1}, program=WAMProgram.JOINT)


class ChunkingTests(unittest.TestCase):
    def test_temporal_ensembler_blends_overlapping_chunks(self):
        ensembler = TemporalEnsembler(decay=0.5)
        ensembler.add([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        ensembler.add([[10.0, 10.0], [10.0, 10.0]])
        self.assertEqual(ensembler.pending(), 3)
        first = ensembler.next()
        second = ensembler.next()
        self.assertGreater(first[0], 0.0)
        self.assertLess(first[0], 10.0)
        self.assertEqual(first, second)
        self.assertEqual(ensembler.next(), [0.0, 0.0])
        self.assertEqual(ensembler.pending(), 0)
        with self.assertRaises(StopIteration):
            ensembler.next()

    def test_async_prefetcher_returns_background_result(self):
        with AsyncPrefetcher(workers=1) as prefetcher:
            prefetcher.submit(lambda value: value + 1, 41)
            self.assertEqual(prefetcher.result(timeout=2), 42)
            self.assertEqual(prefetcher.take(timeout=2), 42)

    def test_realtime_policy_uses_prefetched_chunk(self):
        model = FunctionWAMModel(lambda obs, **kwargs: [[1, 1], [1, 1]])
        with RealtimePolicy(model, prefetch=True) as policy:
            policy.prefetch({"image": 1})
            policy.prefetcher.result(timeout=2)
            self.assertEqual(policy.act(), [1, 1])
            self.assertGreater(policy.ensemble.pending(), 0)


if __name__ == "__main__":
    unittest.main()
