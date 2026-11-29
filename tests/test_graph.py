import unittest

from nexus import FunctionNode, Graph, LocalRuntime, NodeExecutionError
from nexus.core.node import Node


class RecordingNode(Node):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.seen = None

    def step(self, inputs, ctx):
        self.seen = dict(inputs)
        ctx.setdefault("visits", []).append(self.name)
        return sum(inputs.values())


class SpyRuntime(LocalRuntime):
    def __init__(self) -> None:
        self.calls = []

    def execute(self, node, inputs, ctx):
        self.calls.append(node.name)
        return super().execute(node, inputs, ctx)


class GraphTests(unittest.TestCase):
    def test_runs_in_topological_order_and_forwards_values(self):
        graph = Graph("math")
        graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
        graph.add_node(FunctionNode(lambda a, b: a * b, name="mul"))
        graph.connect("x", "inc", key="x")
        graph.connect("y", "mul", key="a")
        graph.connect("inc", "mul", key="b")

        self.assertEqual(graph.run({"x": 2, "y": 3}), {"inc": 3, "mul": 9})
        self.assertEqual(graph.order(), ["inc", "mul"])

    def test_missing_external_input_is_reported(self):
        graph = Graph()
        graph.add_node(FunctionNode(lambda x: x, name="echo"))
        graph.connect("x", "echo", key="x")
        with self.assertRaisesRegex(ValueError, "missing graph inputs: x"):
            graph.run({})

    def test_cycle_is_rejected(self):
        graph = Graph()
        graph.add_node(FunctionNode(lambda x: x, name="a"))
        graph.add_node(FunctionNode(lambda x: x, name="b"))
        graph.connect("a", "b", key="x")
        graph.connect("b", "a", key="x")
        with self.assertRaisesRegex(ValueError, "cycle detected"):
            graph.order()

    def test_context_is_shared_and_runtime_is_pluggable(self):
        first = RecordingNode("first")
        second = RecordingNode("second")
        graph = Graph()
        graph.add_node(first)
        graph.add_node(second)
        graph.connect("a", "first", key="a")
        graph.connect("b", "first", key="b")
        graph.connect("first", "second", key="first")

        runtime = SpyRuntime()
        ctx = {}
        result = graph.run({"a": 1, "b": 2}, ctx=ctx, runtime=runtime)

        self.assertEqual(result, {"first": 3, "second": 3})
        self.assertEqual(first.seen, {"a": 1, "b": 2})
        self.assertEqual(second.seen, {"first": 3})
        self.assertEqual(ctx["visits"], ["first", "second"])
        self.assertEqual(runtime.calls, ["first", "second"])

    def test_validate_and_describe(self):
        graph = Graph("inspect")
        graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
        graph.connect("x", "inc", key="x")

        with self.assertRaisesRegex(ValueError, "missing graph inputs: x"):
            graph.validate()
        self.assertTrue(graph.validate({"x": 1}))
        self.assertEqual(graph.describe()["order"], ["inc"])
        self.assertEqual(graph.describe()["edges"], [{"from": "x", "to": "inc", "key": "x"}])

    def test_node_failure_reports_node_name_and_keeps_cause(self):
        graph = Graph("failure")
        graph.add_node(FunctionNode(lambda: 1 / 0, name="explode"))

        with self.assertRaises(NodeExecutionError) as caught:
            graph.run()
        self.assertIn("explode", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, ZeroDivisionError)


if __name__ == "__main__":
    unittest.main()
