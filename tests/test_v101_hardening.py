"""Regression tests for real-world runtime hardening (post-v1.0.1)."""

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
import email.utils

from nexus import (
    ClusterRuntime,
    ComposedWAM,
    Contract,
    FunctionActionExpert,
    FunctionFuturePredictor,
    FunctionInstr,
    HTTPVLAModel,
    Job,
    Plan,
    Policy,
    TemporalEnsembler,
    WAMProgram,
)
from nexus.checkpoint import CheckpointError, JsonCheckpointStore
from nexus.cli import main
from nexus.core.errors import InferenceError
from nexus.state import EffectLedger, InMemoryStateStore
from nexus.wam.chunk import AsyncPrefetcher, ChunkPolicy


class CheckpointHardeningTests(unittest.TestCase):
    def test_transient_windows_replace_lock_is_retried(self):
        store = JsonCheckpointStore()
        real_replace = os.replace
        calls = {"count": 0}

        def flaky_replace(source, destination):
            calls["count"] += 1
            if calls["count"] == 1:
                raise PermissionError("temporarily locked")
            return real_replace(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            with mock.patch("nexus.checkpoint.os.replace", side_effect=flaky_replace):
                store.save(path, {"value": 7})
            self.assertEqual(calls["count"], 2)
            self.assertEqual(store.load(path)["value"], 7)


class StateHardeningTests(unittest.TestCase):
    def test_reading_an_unknown_session_does_not_leak_entries(self):
        store = InMemoryStateStore()
        self.assertIsNone(store.get("missing", "key"))
        self.assertEqual(store.state_dict()["sessions"], {})

    def test_effect_records_ignore_unknown_future_fields(self):
        ledger = EffectLedger()
        ledger.load_state_dict(
            {"records": [{"name": "sent", "status": "committed", "future": True}]}
        )
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger.records[0].name, "sent")

    def test_malformed_effect_records_raise_checkpoint_error(self):
        ledger = EffectLedger()
        with self.assertRaises(CheckpointError):
            ledger.load_state_dict({"records": [{"status": "committed"}]})


class PrefetchStatsTests(unittest.TestCase):
    def test_completed_is_counted_once_when_result_is_read_twice(self):
        with AsyncPrefetcher(lambda value: value + 1) as prefetcher:
            prefetcher.submit(1)
            self.assertEqual(prefetcher.result(timeout=2), 2)
            self.assertEqual(prefetcher.take(timeout=2), 2)
            self.assertEqual(prefetcher.stats()["completed"], 1)

    def test_prefetch_replaces_an_unconsumed_completed_chunk(self):
        with ChunkPolicy(lambda observation: [observation], chunk_size=2) as policy:
            policy.prefetch(1)
            self.assertEqual(policy.prefetcher.result(timeout=2), [1])
            self.assertTrue(policy.prefetcher.done())
            policy.prefetch(2)
            self.assertEqual(policy.prefetcher.take(timeout=2), [2])
            self.assertEqual(policy.stats["new_chunk"], 2)


class PolicyCheckpointTests(unittest.TestCase):
    def test_wrong_action_count_is_rejected_without_mutating_the_engine(self):
        engine = Policy(n_actions=2, n_features=2, seed=1)
        before = engine.state_dict()
        with self.assertRaisesRegex(ValueError, "action rows"):
            engine.load_state_dict({"weights": [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]})
        self.assertEqual(engine.state_dict(), before)

    def test_wrong_feature_width_is_rejected(self):
        engine = Policy(n_actions=2, n_features=2, seed=1)
        with self.assertRaisesRegex(ValueError, "width"):
            engine.load_state_dict({"weights": [[0.0], [1.0]]})

    def test_value_head_width_is_validated(self):
        engine = Policy(n_actions=2, n_features=2, seed=1)
        with self.assertRaisesRegex(ValueError, "value weights"):
            engine.load_state_dict({
                "weights": [[0.0, 0.0], [1.0, 1.0]],
                "value_weights": [0.0],
            })

    def test_malformed_mlp_weights_do_not_half_load(self):
        engine = Policy(n_actions=2, n_features=2, hidden_sizes=(4,), seed=1)
        engine._mlp.ensure([0.0, 0.0])
        corrupted = json.loads(json.dumps(engine.state_dict()))
        corrupted["mlp"]["weights"][0][0][0] = "not-a-number"
        before = engine.state_dict()
        with self.assertRaisesRegex(ValueError, "malformed MLP"):
            engine.load_state_dict(corrupted)
        self.assertEqual(engine.state_dict(), before)


class ClusterRuntimeTests(unittest.TestCase):
    def test_non_positive_workers_are_rejected(self):
        with self.assertRaises(ValueError):
            ClusterRuntime(workers=0)


class DecoupledWamTests(unittest.TestCase):
    def test_single_branch_programs_do_not_start_a_thread_pool(self):
        def no_pool(*args, **kwargs):
            raise AssertionError("a single-branch program should run inline")

        with mock.patch("nexus.wam.base.ThreadPoolExecutor", side_effect=no_pool):
            action_only = ComposedWAM(
                action=FunctionActionExpert(lambda observation, **kwargs: [[1.0, 2.0]])
            )
            self.assertEqual(
                action_only.predict({"image": 1}, program=WAMProgram.DECOUPLED).actions,
                [[1.0, 2.0]],
            )
            future_only = ComposedWAM(
                future=FunctionFuturePredictor(
                    lambda observation, **kwargs: {"latents": [3.0]}
                )
            )
            prediction = future_only.predict(
                {"image": 1}, program=WAMProgram.DECOUPLED
            )
            self.assertEqual(prediction.latents, [3.0])


class TemporalEnsemblerValidationTests(unittest.TestCase):
    def test_malformed_chunk_state_raises_value_error(self):
        with self.assertRaises(ValueError):
            TemporalEnsembler().load_state_dict({
                "format": "nexus-temporal-ensembler-v1",
                "chunks": [{"actions": [], "start": 0}],
            })


class JobReprTests(unittest.TestCase):
    def test_repr_never_raises_when_compilation_fails(self):
        job = Job("broken", Contract("broken"),
                  plan=Plan.sequence(
                      "broken", [FunctionInstr(lambda value: value, name="step")],
                      contract=Contract("broken")))
        with mock.patch.object(Job, "compile", side_effect=RuntimeError("boom")):
            self.assertIn("broken", repr(job))


class HTTPVLARetryPolicyTests(unittest.TestCase):
    class _Error:
        def __init__(self, header=None):
            self.headers = {} if header is None else {"Retry-After": header}

    def test_retry_after_seconds_and_http_date_are_capped(self):
        model = HTTPVLAModel("http://example.test/act")
        self.assertEqual(model._retry_delay(self._Error("2"), 0), 2.0)
        self.assertEqual(model._retry_delay(self._Error("300"), 0), 5.0)
        future = email.utils.format_datetime(
            datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        self.assertEqual(model._retry_delay(self._Error(future), 0), 5.0)
        self.assertIsNone(model._parse_retry_after("not a date"))


class HTTPVLAResilienceTests(unittest.TestCase):
    def setUp(self):
        test = self

        class Handler(BaseHTTPRequestHandler):
            responses = []
            calls = 0

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                type(self).calls += 1
                index = min(type(self).calls - 1, len(type(self).responses) - 1)
                status, body = type(self).responses[index]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.handler = Handler
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = "http://127.0.0.1:%d/act" % self.server.server_port
        test.addCleanup(self._stop)

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_transient_503_is_retried(self):
        self.handler.responses = [
            (503, b'{"error": "busy"}'),
            (200, b'{"action": [1, 2]}'),
        ]
        self.handler.calls = 0
        model = HTTPVLAModel(self.endpoint, retries=1, retry_backoff=0)
        self.assertEqual(model.infer({"image": 1}), [1, 2])
        self.assertEqual(self.handler.calls, 2)

    def test_client_error_is_not_retried(self):
        self.handler.responses = [(400, b'{"error": "bad request"}')]
        self.handler.calls = 0
        model = HTTPVLAModel(self.endpoint, retries=3, retry_backoff=0)
        with self.assertRaises(InferenceError):
            model.infer({"image": 1})
        self.assertEqual(self.handler.calls, 1)

    def test_non_json_response_is_reported_clearly(self):
        self.handler.responses = [(200, b"<html>proxy error</html>")]
        self.handler.calls = 0
        model = HTTPVLAModel(self.endpoint)
        with self.assertRaisesRegex(InferenceError, "invalid or truncated"):
            model.infer({"image": 1})

    def test_chunk_size_can_be_configured_per_chunk(self):
        self.handler.responses = [
            (200, b'{"actions": [[1], [2], [3], [4], [5]]}'),
        ]
        self.handler.calls = 0
        model = HTTPVLAModel(self.endpoint, chunked=True, chunk_size=2)
        self.assertEqual(list(model.infer_chunk({"image": 1})), [[1], [2]])
        self.assertEqual(
            list(model.infer_chunk({"image": 1}, chunk_size=3)), [[1], [2], [3]]
        )


class CLIFailureTests(unittest.TestCase):
    def test_invalid_training_arguments_return_a_clean_error(self):
        error = io.StringIO()
        with redirect_stderr(error):
            code = main(["train", "--env", "toy", "--episodes", "0", "--steps", "1"])
        self.assertEqual(code, 1)
        self.assertIn("episodes", error.getvalue())


if __name__ == "__main__":
    unittest.main()
