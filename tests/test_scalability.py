import threading
import unittest

from nexus import (
    BanditEnv,
    ClusterRuntime,
    FunctionNode,
    Graph,
    NodeExecutionError,
    ParallelRollout,
    PPOEngine,
    update_from_rollouts,
)


class ParallelGraphTests(unittest.TestCase):
    def test_levels_group_independent_nodes(self):
        graph = Graph("levels")
        graph.add_node(FunctionNode(lambda: 1, name="first"))
        graph.add_node(FunctionNode(lambda: 2, name="second"))
        graph.add_node(FunctionNode(lambda first, second: first + second, name="sum"))
        graph.connect("first", "sum")
        graph.connect("second", "sum")
        self.assertEqual(graph.levels(), [["first", "second"], ["sum"]])
        self.assertEqual(graph.order(), ["first", "second", "sum"])

    def test_cluster_runtime_runs_independent_nodes_concurrently(self):
        barrier = threading.Barrier(2, timeout=3)

        def left():
            barrier.wait()
            return 1

        def right():
            barrier.wait()
            return 2

        graph = Graph("parallel")
        graph.add_node(FunctionNode(left, name="left"))
        graph.add_node(FunctionNode(right, name="right"))
        graph.add_node(FunctionNode(lambda left, right: left + right, name="sum"))
        graph.connect("left", "sum")
        graph.connect("right", "sum")

        result = graph.run(runtime=ClusterRuntime(workers=2))
        self.assertEqual(result, {"left": 1, "right": 2, "sum": 3})

    def test_parallel_errors_keep_node_name_and_cause(self):
        graph = Graph("failure")
        graph.add_node(FunctionNode(lambda: 1 / 0, name="explode"))
        with self.assertRaisesRegex(NodeExecutionError, "node 'explode' failed"):
            graph.run(runtime=ClusterRuntime(workers=2))


class ParallelRolloutTests(unittest.TestCase):
    def test_rollouts_are_flat_and_ppo_compatible(self):
        policy = PPOEngine(n_actions=3, seed=5)
        collector = ParallelRollout(
            lambda seed=None: BanditEnv(seed=seed), policy, workers=3, seed=11
        )
        batch = collector.collect(episodes=9, max_steps=1)
        self.assertEqual(batch.episodes, 9)
        self.assertEqual(len(batch.rewards), 9)
        self.assertGreaterEqual(len(batch.experiences), 9)
        self.assertEqual(batch.stats()["episodes"], 9)

        stats = update_from_rollouts(PPOEngine(n_actions=3, seed=6), batch)
        self.assertIn("mean_return", stats)


if __name__ == "__main__":
    unittest.main()
