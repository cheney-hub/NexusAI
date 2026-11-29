"""v0.8 P0 semantic plan layer: contracts compile onto Graph Runtime."""

import tempfile
import unittest
from pathlib import Path

from nexus import (
    Action,
    Behavior,
    CapabilityError,
    Contract,
    Effect,
    ExecutionPolicy,
    FunctionInstruction,
    JoinPolicy,
    PlanCompiler,
    PlanValidationError,
    QoS,
    RetryPolicy,
    Task,
    promote_task,
)


def inc(value):
    return {"value": value + 1}


def double(value):
    return {"value": value * 2}


def value_contract(name):
    return Contract(
        name,
        inputs={"value": "int"},
        outputs={"value": "int"},
    )


def value_task(name, steps, **kwargs):
    behavior = Behavior.sequence(name, steps, contract=value_contract(name))
    return Task(name, value_contract(name), behavior, **kwargs)


class CompileTests(unittest.TestCase):
    def test_sequence_compiles_to_graph_and_runs(self):
        first = FunctionInstruction(inc, contract=value_contract("inc"), name="inc")
        second = FunctionInstruction(double, contract=value_contract("double"), name="double")
        contract = value_contract("calc")
        action = Action.sequence("calc", (first, second), contract=contract)
        behavior = Behavior.sequence("calc-behavior", (action,), contract=contract)
        task = Task("calc", contract, behavior)

        compiled = task.compile()
        description = compiled.describe()
        self.assertEqual(len(description["nodes"]), 2)
        self.assertEqual(description["inputs"], ["value"])
        self.assertEqual(
            [(edge["from"], edge["to"], edge["key"]) for edge in description["edges"]],
            [
                ("value", "calc:0-inc", "value"),
                ("calc:0-inc", "calc:1-double", "value"),
            ],
        )
        self.assertEqual(task.run(2).value, {"value": 6})
        self.assertEqual(PlanCompiler.compile(action).digest, compiled.digest)

    def test_parallel_join_all_and_any(self):
        contract = Contract(
            "flag",
            inputs={"value": "int"},
            outputs={"ok": "bool", "value": "int"},
        )
        left = FunctionInstruction(
            lambda value: {"ok": True, "value": value}, contract=contract, name="left"
        )
        right = FunctionInstruction(
            lambda value: {"ok": True, "value": value + 1}, contract=contract, name="right"
        )
        all_behavior = Behavior.parallel("p-all", (left, right), join=JoinPolicy.ALL)
        all_task = Task("p-all", contract, all_behavior)
        all_result = all_task.run(1)
        self.assertTrue(all_result.value["ok"])
        self.assertEqual(len(all_result.value["results"]), 2)

        failed = FunctionInstruction(
            lambda value: {"ok": False, "value": value}, contract=contract, name="failed"
        )
        any_behavior = Behavior.parallel("p-any", (failed, right), join=JoinPolicy.ANY)
        any_result = Task("p-any", contract, any_behavior).run(1)
        self.assertTrue(any_result.value["ok"])
        self.assertEqual(any_result.value["result"]["value"], 2)


class SafetyTests(unittest.TestCase):
    def test_promotion_guard_rejects_unguarded_effects(self):
        unsafe_contract = Contract(
            "pick",
            inputs={"value": "int"},
            outputs={"value": "int"},
            effects=(Effect("move_arm", target="arm-left"),),
        )
        behavior = Behavior.sequence(
            "pick", (FunctionInstruction(inc, name="inc"),), contract=unsafe_contract
        )
        task = Task("pick", unsafe_contract, behavior)
        with self.assertRaises(PlanValidationError):
            promote_task(task, strict=True)

        guarded = Contract(
            "pick",
            inputs={"value": "int"},
            outputs={"value": "int"},
            effects=(Effect("move_arm", target="arm-left", idempotency_key="pick-1"),),
            qos=QoS(idempotency="key"),
        )
        guarded_behavior = Behavior.sequence(
            "pick", (FunctionInstruction(inc, name="inc"),), contract=guarded
        )
        promoted = promote_task(Task("pick", guarded, guarded_behavior), strict=True)
        self.assertEqual(promoted.name, "pick")

    def test_capability_failure_happens_before_execution(self):
        calls = []

        def counted(value):
            calls.append(value)
            return {"value": value}

        instruction = FunctionInstruction(
            counted,
            contract=Contract("counted", inputs={"value": "int"}, outputs={"value": "int"}),
            name="counted",
        )
        contract = Contract(
            "distributed",
            inputs={"value": "int"},
            outputs={"value": "int"},
            capabilities=("runtime.distributed",),
        )
        behavior = Behavior.sequence("distributed", (instruction,), contract=contract)
        task = Task("distributed", contract, behavior)
        with self.assertRaises(CapabilityError):
            task.run(1)
        self.assertEqual(calls, [])

    def test_sessions_are_isolated(self):
        def observe(value, *, env):
            key = env.session.key()
            seen = list(env.state_store.get(key, "seen", ()))
            seen.append(value)
            env.state_store.set(key, "seen", seen)
            return {"value": seen}

        observe_instruction = FunctionInstruction(
            observe,
            contract=Contract("observe", inputs={"value": "int"}, outputs={"value": "list"}),
            name="observe",
            pass_env=True,
        )
        task = value_task("observe", (observe_instruction,))
        left = task.run(1, session="robot-a")
        right = task.run(2, session="robot-b")
        again = task.run(3, session="robot-a")
        self.assertEqual(left.value, {"value": [1]})
        self.assertEqual(right.value, {"value": [2]})
        self.assertEqual(again.value, {"value": [1, 3]})


class ResumeTests(unittest.TestCase):
    def test_checkpoint_reuses_completed_outputs(self):
        calls = []

        def counted(value):
            calls.append(value)
            return {"value": value + 1}

        instruction = FunctionInstruction(
            counted, contract=value_contract("counted"), name="counted"
        )
        task = value_task("resume", (instruction,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.json.gz"
            first = task.run(1, checkpoint=path)
            self.assertEqual(calls, [1])
            self.assertEqual(first.completed, ["resume-0:0-counted"])

            resumed_task = value_task(
                "resume",
                (instruction,),
                policy=ExecutionPolicy(replay="from_checkpoint"),
            )
            second = resumed_task.run(999, checkpoint=path)
            self.assertEqual(calls, [1])
            self.assertEqual(second.value, first.value)
            self.assertEqual(second.attempt, 1)

    def test_retry_policy_replays_from_partial_progress(self):
        calls = []

        def flaky(value):
            calls.append(value)
            if len(calls) == 1:
                raise ValueError("transient")
            return {"value": value + 1}

        instruction = FunctionInstruction(
            flaky, contract=value_contract("flaky"), name="flaky"
        )
        task = value_task(
            "retry",
            (instruction,),
            policy=ExecutionPolicy(retry=RetryPolicy(max_attempts=2, retry_all=True)),
        )
        result = task.run(1)
        self.assertEqual(result.value, {"value": 2})
        self.assertEqual(result.attempt, 2)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
