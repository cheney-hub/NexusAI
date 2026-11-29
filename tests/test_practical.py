"""Tests for practical Gymnasium, MLP and VLA HTTP integration."""

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from nexus import ActionChunk, BanditEnv, HTTPVLAModel, PPOEngine
from nexus.cli import main


def greedy_accuracy(engine: PPOEngine) -> float:
    states = [[-1.0], [0.0], [1.0]]
    return sum(
        engine.act(state, greedy=True) == int(state[0]) + 1 for state in states
    ) / len(states)


class NativeGymEnv:
    """Minimal Gymnasium-style env: reset pair and 5-value step."""

    def reset(self, *, seed=None, options=None):
        return [1.0], {"seed": seed}

    def step(self, action):
        return [0.0], 1.0, False, True, {"timeout": True}


class PracticalPPOTests(unittest.TestCase):
    def test_native_gymnasium_api_is_supported(self):
        engine = PPOEngine(n_actions=2, epochs=1, seed=1)
        stats = engine.learn(NativeGymEnv(), episodes=2, max_steps=1)
        self.assertEqual(stats["truncated"], 2)
        self.assertGreater(stats["updates"], 0)

    def test_truncation_bootstraps_but_termination_does_not(self):
        def engine_with_value(value: float) -> PPOEngine:
            engine = PPOEngine(
                n_actions=2,
                gamma=0.5,
                lam=1.0,
                epochs=1,
                normalize_advantage=False,
                seed=2,
            )
            engine.value._ensure(1)
            engine.value.weights = [0.0]
            engine.value.bias = value
            return engine

        transition = {
            "state": [1.0],
            "action": 0,
            "reward": 0.0,
            "next_state": [1.0],
        }
        terminated = engine_with_value(2.0).update(
            [{**transition, "terminated": True, "truncated": False}]
        )
        truncated = engine_with_value(2.0).update(
            [{**transition, "terminated": False, "truncated": True}]
        )
        self.assertAlmostEqual(terminated["mean_return"], 0.0)
        self.assertAlmostEqual(truncated["mean_return"], 1.0)

    def test_mlp_policy_learns_and_round_trips(self):
        engine = PPOEngine(
            n_actions=3, lr=0.2, hidden_sizes=(8,), epochs=2, seed=3
        )
        before = greedy_accuracy(engine)
        stats = engine.learn(BanditEnv(seed=3), episodes=200, max_steps=1)
        self.assertGreater(stats["updates"], 0)
        self.assertGreaterEqual(greedy_accuracy(engine), before)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "mlp.json"
            engine.save(path)
            restored = PPOEngine.load(path)
        self.assertEqual(restored.state_dict(), engine.state_dict())
        self.assertEqual(restored.policy_type, "mlp")

    def test_legacy_checkpoint_is_still_loadable(self):
        legacy = {
            "format": "nexus-ppo-engine-v1",
            "hyperparameters": {
                "n_actions": 2,
                "n_features": 1,
                "lr": 0.1,
                "gamma": 0.99,
                "lam": 0.95,
                "clip": 0.2,
                "epochs": 2,
                "minibatch_size": 0,
                "value_lr": 0.01,
                "value_epochs": 1,
            },
            "weights": [[0.1], [-0.1]],
            "value_weights": [0.0],
            "value_bias": 0.0,
            "baseline": 0.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            engine = PPOEngine.load(path)
        self.assertEqual(engine.weights, [[0.1], [-0.1]])
        self.assertFalse(engine.normalize_advantage)

    def test_cli_can_train_mlp_policy(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(
                [
                    "train", "--env", "toy", "--episodes", "3", "--steps", "1",
                    "--policy", "mlp", "--hidden", "8", "--seed", "1",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("mean_reward", output.getvalue())


class HTTPVLATests(unittest.TestCase):
    def setUp(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(payload)
                body = json.dumps({"action": [0.1, 0.2, 0.3]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.received = received
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}/act"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_http_model_posts_observation_and_returns_action(self):
        model = HTTPVLAModel(
            self.endpoint, instruction="pick up the fork", unnorm_key="bridge_orig"
        )
        self.assertEqual(model.infer({"image": [1, 2, 3]}), [0.1, 0.2, 0.3])
        self.assertEqual(
            self.received[0],
            {
                "image": [1, 2, 3],
                "instruction": "pick up the fork",
                "unnorm_key": "bridge_orig",
            },
        )

    def test_action_chunk_consumes_actions(self):
        chunk = ActionChunk([[1, 2], [3, 4]])
        self.assertEqual(chunk.next(), [1, 2])
        self.assertEqual(len(chunk), 1)
        self.assertEqual(chunk.next(), [3, 4])
        with self.assertRaises(StopIteration):
            chunk.next()
        chunk.reset()
        self.assertEqual(chunk.next(), [1, 2])


if __name__ == "__main__":
    unittest.main()
