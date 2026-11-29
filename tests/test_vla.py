import unittest

from nexus import FunctionNode, Graph, VLARegistry
from nexus.vla import AdapterSlot, FunctionVLAModel


class VLATests(unittest.TestCase):
    def test_builtin_slots_are_discoverable_but_not_implemented(self):
        local = VLARegistry()
        self.assertEqual(
            local.list(), ["gr00t", "lingbot-vla", "openvla", "pi0"]
        )
        model = local.load("openvla")
        self.assertIsInstance(model, AdapterSlot)
        self.assertTrue(local.is_slot("openvla"))
        with self.assertRaisesRegex(NotImplementedError, "adapter slot"):
            model.infer({"image": None})

    def test_register_factory_and_run_inside_graph(self):
        local = VLARegistry()

        @local.register("toy-vla")
        def make_model(offset):
            return FunctionVLAModel(
                lambda observation: observation + offset, name="toy-vla"
            )

        self.assertFalse(local.is_slot("toy-vla"))
        model = local.load("toy-vla", offset=2)
        self.assertEqual(model.infer(3), 5)

        graph = Graph("vla")
        graph.add_node(FunctionNode(lambda x: local.load("toy-vla", offset=2).infer(x), name="policy"))
        graph.connect("observation", "policy", key="x")
        self.assertEqual(graph.run({"observation": 3}), {"policy": 5})

    def test_unknown_backend_and_bad_factory_are_rejected(self):
        local = VLARegistry()
        with self.assertRaises(KeyError):
            local.load("missing")

        local.register("bad", lambda: "not a model")
        with self.assertRaisesRegex(TypeError, "must return a VLAModel"):
            local.load("bad")


if __name__ == "__main__":
    unittest.main()
