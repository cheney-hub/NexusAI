import tempfile
import unittest
from pathlib import Path

from nexus import BanditEnv, GRPO


class GRPOTests(unittest.TestCase):
    def test_group_relative_advantage_prefers_high_reward_action(self):
        groups = [
            [
                [{"state": [1.0], "action": 2, "reward": 1.0}],
                [{"state": [1.0], "action": 0, "reward": -1.0}],
            ]
        ]
        engine = GRPO(
            n_actions=3, lr=0.5, epochs=5, group_size=2, beta=0.0, seed=1
        )
        before = engine.probs([1.0])[2]
        stats = engine.update(groups)
        after = engine.probs([1.0])[2]
        self.assertGreater(after, before)
        self.assertEqual(stats["groups"], 1)
        self.assertEqual(stats["transitions"], 2)
        self.assertIn("kl", stats)

    def test_equal_group_rewards_have_zero_advantage(self):
        groups = [
            [
                [{"state": [1.0], "action": 0, "reward": 1.0}],
                [{"state": [1.0], "action": 1, "reward": 1.0}],
            ]
        ]
        engine = GRPO(n_actions=2, group_size=2, beta=0.0, seed=2)
        before = engine.probs([1.0])
        stats = engine.update(groups)
        after = engine.probs([1.0])
        self.assertAlmostEqual(stats["mean_advantage"], 0.0)
        for old, new in zip(before, after):
            self.assertAlmostEqual(old, new)

    def test_learn_and_checkpoint_round_trip(self):
        engine = GRPO(n_actions=3, group_size=3, epochs=2, seed=3)
        stats = engine.learn(BanditEnv(seed=3), episodes=3, max_steps=1)
        self.assertEqual(stats["episodes"], 3)
        self.assertIn("mean_reward", stats)
        self.assertGreater(stats["updates"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grpo.json"
            engine.save(path)
            restored = GRPO.load(path)
        self.assertEqual(restored.state_dict(), engine.state_dict())


if __name__ == "__main__":
    unittest.main()
