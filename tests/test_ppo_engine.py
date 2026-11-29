import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from nexus import BanditEnv, PPOEngine
from nexus.cli import main


def accuracy(engine: PPOEngine) -> float:
    states = [[-1.0], [0.0], [1.0]]
    hits = sum(engine.act(state, greedy=True) == int(state[0]) + 1 for state in states)
    return hits / len(states)


class PPOEngineTests(unittest.TestCase):
    def test_engine_learns_with_critic_and_gae(self):
        engine = PPOEngine(
            n_actions=3, lr=0.2, gamma=0.99, lam=0.95, epochs=2, seed=3
        )
        before = accuracy(engine)
        stats = engine.learn(BanditEnv(seed=3), episodes=200, max_steps=1)

        self.assertGreater(stats["updates"], 0)
        self.assertIn("mean_advantage", stats)
        self.assertGreaterEqual(accuracy(engine), before)

    def test_minibatch_update_and_checkpoint_round_trip(self):
        engine = PPOEngine(
            n_actions=3, lr=0.1, epochs=2, minibatch_size=2, seed=4
        )
        stats = engine.update(
            [
                {
                    "state": [1.0],
                    "action": 2,
                    "reward": 1.0,
                    "next_state": [0.0],
                    "done": False,
                }
                for _ in range(8)
            ]
        )
        self.assertGreater(stats["updates"], 0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engine.json"
            engine.save(path)
            restored = PPOEngine.load(path)

        self.assertEqual(restored.state_dict(), engine.state_dict())

    def test_gym_adapter_reports_missing_optional_dependency(self):
        if importlib.util.find_spec("gymnasium") is not None:
            self.skipTest("gymnasium is installed")
        from nexus.learning.gym_env import GymEnvAdapter

        with self.assertRaisesRegex(RuntimeError, "gym"):
            GymEnvAdapter("CartPole-v1")

    def test_cli_train_toy_runs(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(
                ["train", "--env", "toy", "--episodes", "5", "--steps", "1", "--seed", "1"]
            )
        self.assertEqual(code, 0)
        self.assertIn("mean_reward", output.getvalue())


if __name__ == "__main__":
    unittest.main()
