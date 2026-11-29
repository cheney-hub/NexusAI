import random
import unittest

from nexus import PPO, Trainer


class ToyBandit:
    """Action 0/1/2 is correct for observation -1/0/+1."""

    def __init__(self, seed: int = 1) -> None:
        self.rng = random.Random(seed)
        self.state = 0.0

    def reset(self):
        self.state = self.rng.choice([-1.0, 0.0, 1.0])
        return [self.state]

    def step(self, action: int):
        reward = 1.0 if action == int(self.state) + 1 else -0.2
        self.state = 0.0
        return [self.state], reward, True, {}


def greedy_accuracy(policy: PPO) -> float:
    states = [[-1.0], [0.0], [1.0]]
    hits = sum(policy.act(state, greedy=True) == int(state[0]) + 1 for state in states)
    return hits / len(states)


class LearningTests(unittest.TestCase):
    def test_trainer_fit_reduces_loss_and_predicts(self):
        trainer = Trainer(lr=0.05, epochs=300)
        result = trainer.fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])

        self.assertLess(result["history"][-1], result["history"][0])
        self.assertAlmostEqual(trainer.predict([5])[0], 11.0, delta=0.5)
        self.assertEqual(len(result["history"]), 300)

    def test_trainer_validates_input(self):
        with self.assertRaises(ValueError):
            Trainer().fit([1, 2], [1])

    def test_ppo_learn_returns_stats_and_improves_policy(self):
        policy = PPO(n_actions=3, lr=0.2, epochs=4, seed=1)
        before = greedy_accuracy(policy)
        stats = policy.learn(ToyBandit(seed=1), episodes=200, max_steps=1)

        self.assertEqual(stats["episodes"], 200)
        self.assertGreater(stats["updates"], 0)
        self.assertGreaterEqual(greedy_accuracy(policy), before)

    def test_ppo_update_accepts_external_experiences(self):
        policy = PPO(n_actions=3, lr=0.2, epochs=2, seed=5)
        stats = policy.update(
            [{"state": [1.0], "action": 2, "reward": 1.0} for _ in range(20)]
        )
        self.assertGreater(stats["updates"], 0)
        self.assertIn("baseline", stats)
        with self.assertRaises(ValueError):
            policy.update([])


if __name__ == "__main__":
    unittest.main()
