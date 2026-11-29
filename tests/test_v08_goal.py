"""v0.8.1 P1: Goal multi-task success and task-level DAG scheduling."""

import tempfile
import unittest
from pathlib import Path

from nexus import (
    Behavior,
    Bind,
    CapabilityError,
    Contract,
    Effect,
    ExecutionPolicy,
    FunctionInstruction,
    Goal,
    GoalSuccess,
    PlanCompiler,
    PlanValidationError,
    QoS,
    Task,
    promote_goal,
)


def inc(value):
    return {"value": value + 1}


def double(value):
    return {"value": value * 2}


def fail(value):
    raise ValueError("deliberate failure")


def value_contract(name):
    return Contract(name, inputs={"value": "int"}, outputs={"value": "int"})


def make_task(name, fn, *, contract=None, capabilities=()):
    contract = contract or value_contract(name)
    step = FunctionInstruction(
        fn, contract=contract, name=name, capabilities=capabilities
    )
    return Task(name, contract, Behavior.sequence(name, (step,), contract=contract))


class GoalCompileTests(unittest.TestCase):
    def test_sequence_dag_compiles_and_runs(self):
        contract = value_contract("calc")
        first = make_task("inc", inc)
        second = make_task("double", double)
        goal = Goal.sequence("calc", contract, (first, second))

        compiled = goal.compile()
        description = compiled.describe()
        self.assertIn("inc", description["nodes"])
        self.assertIn("double", description["nodes"])
        self.assertIn("calc:join", description["nodes"])
        edges = [(e["from"], e["to"], e["key"]) for e in description["edges"]]
        self.assertIn(("value", "inc", "value"), edges)
        self.assertTrue(any(e[1] == "double" for e in edges))

        result = goal.run(2)
        self.assertTrue(result.ok)
        self.assertEqual(result.value, [{"value": 3}, {"value": 6}])
        self.assertEqual(set(result.results), {"inc", "double"})

    def test_custom_dag_edges(self):
        contract = value_contract("custom")
        a = make_task("a", inc)
        b = make_task("b", double)
        goal = Goal(
            "custom",
            contract,
            (a, b),
            edges=(Bind("value", "a", key="value"), Bind("a", "b", key="value")),
        )
        result = goal.run(3)
        self.assertTrue(result.ok)
        self.assertEqual(result.results["b"].value, {"value": 8})

    def test_invalid_edge_rejected(self):
        contract = value_contract("bad")
        task = make_task("a", inc)
        with self.assertRaises(PlanValidationError):
            Goal("bad", contract, (task,), edges=(Bind("a", "missing", key="value"),))

    def test_cycle_detected(self):
        contract = value_contract("cycle")
        a = make_task("a", inc)
        b = make_task("b", double)
        goal = Goal(
            "cycle",
            contract,
            (a, b),
            edges=(
                Bind("a", "b", key="value"),
                Bind("b", "a", key="value"),
            ),
        )
        with self.assertRaises(PlanValidationError):
            goal.compile()

    def test_plan_compiler_accepts_goal(self):
        contract = value_contract("calc")
        goal = Goal.parallel("calc", contract, (make_task("a", inc),))
        self.assertEqual(PlanCompiler.compile(goal).digest, goal.compile().digest)


class GoalSuccessTests(unittest.TestCase):
    def test_all_requires_every_task(self):
        contract = value_contract("all")
        goal = Goal.parallel(
            "all",
            contract,
            (make_task("ok", inc), make_task("bad", fail)),
            success=GoalSuccess.all(),
        )
        result = goal.run(1)
        self.assertFalse(result.ok)
        self.assertEqual(result.results["ok"].ok, True)
        self.assertEqual(result.results["bad"].ok, False)

    def test_any_succeeds_from_one_task(self):
        contract = value_contract("any")
        goal = Goal.parallel(
            "any",
            contract,
            (make_task("bad", fail), make_task("ok", double)),
            success=GoalSuccess.any(),
        )
        result = goal.run(2)
        self.assertTrue(result.ok)
        self.assertEqual(result.value, [{"value": 4}])
        self.assertEqual(result.results["bad"].ok, False)

    def test_quorum_threshold(self):
        contract = value_contract("quorum")
        goal = Goal.parallel(
            "quorum",
            contract,
            (
                make_task("a", inc),
                make_task("b", double),
                make_task("c", fail),
            ),
            success=GoalSuccess.quorum(2),
        )
        result = goal.run(3)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.value), 2)

    def test_custom_predicate(self):
        contract = value_contract("custom")
        goal = Goal.parallel(
            "custom",
            contract,
            (make_task("a", inc), make_task("b", double)),
            success=GoalSuccess.when(
                lambda results: all(r.ok for r in results)
                and results[0].value["value"] == 2
            ),
        )
        self.assertTrue(goal.run(1).ok)
        self.assertFalse(goal.run(5).ok)

    def test_invalid_policy_rejected(self):
        with self.assertRaises(PlanValidationError):
            GoalSuccess("race")
        with self.assertRaises(ValueError):
            GoalSuccess.quorum(0)


class GoalLifecycleTests(unittest.TestCase):
    def test_sessions_are_nested_and_isolated(self):
        observed = []

        def observe(value, *, env):
            observed.append(env.session.key())
            return {"value": value}

        contract = value_contract("observe")
        step = FunctionInstruction(
            observe, contract=contract, name="observe", pass_env=True
        )
        task = Task("observe", contract, Behavior.sequence("observe", (step,)))
        goal = Goal.parallel("g", contract, (task,))

        goal.run(1, session="robot-a")
        goal.run(2, session="robot-b")
        self.assertEqual(observed, ["robot-a/g/attempt-1/observe", "robot-b/g/attempt-1/observe"])

    def test_capability_failure_before_execution(self):
        calls = []

        def counted(value):
            calls.append(value)
            return {"value": value}

        contract = Contract(
            "distributed",
            inputs={"value": "int"},
            outputs={"value": "int"},
            capabilities=("runtime.distributed",),
        )
        goal = Goal.parallel("distributed", contract, (make_task("a", counted),))
        with self.assertRaises(CapabilityError):
            goal.run(1)
        self.assertEqual(calls, [])

    def test_checkpoint_resume_skips_completed_tasks(self):
        calls = []

        def counted(value):
            calls.append(value)
            return {"value": value + 1}

        contract = value_contract("resume")
        first_task = make_task("first", counted)
        second_task = make_task("second", inc)
        goal = Goal.sequence("resume", contract, (first_task, second_task))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "goal.json.gz"
            first = goal.run(1, checkpoint=path)
            self.assertEqual(calls, [1])
            self.assertTrue(first.ok)

            resumed = goal.run(999, checkpoint=path, resume=True)
            self.assertEqual(calls, [1])
            self.assertTrue(resumed.ok)
            self.assertEqual(resumed.value, first.value)

    def test_digest_mismatch_rejected(self):
        contract = value_contract("mismatch")
        goal_a = Goal.parallel("a", contract, (make_task("one", inc),))
        goal_b = Goal.parallel("b", contract, (make_task("one", inc),))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "goal.json"
            goal_a.run(1, checkpoint=path)
            with self.assertRaises(PlanValidationError):
                goal_b.run(1, checkpoint=path, resume=True)

    def test_policy_change_does_not_invalidate_checkpoint(self):
        contract = value_contract("policy")
        task = make_task("a", inc)
        goal = Goal.parallel("policy", contract, (task,))
        resumable = Goal.parallel(
            "policy",
            contract,
            (task,),
            policy=ExecutionPolicy(replay="from_checkpoint"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "goal.json"
            goal.run(1, checkpoint=path)
            result = resumable.run(2, checkpoint=path)
            self.assertTrue(result.ok)
            self.assertEqual(result.results["a"].value, {"value": 2})


class GoalPromotionTests(unittest.TestCase):
    def test_promotion_guard_rejects_unguarded_task_effects(self):
        unsafe = Contract(
            "pick",
            inputs={"value": "int"},
            outputs={"value": "int"},
            effects=(Effect("move_arm", target="arm"),),
        )
        task = make_task("pick", inc, contract=unsafe)
        goal = Goal.parallel("pick-goal", unsafe, (task,))
        with self.assertRaises(PlanValidationError):
            promote_goal(goal, strict=True)

    def test_promoted_goal_is_usable_as_instruction(self):
        contract = value_contract("calc")
        goal = Goal.parallel("calc", contract, (make_task("a", inc),))
        promoted = promote_goal(goal, strict=True)
        self.assertEqual(promoted.name, "calc")
        outer = Goal.parallel(
            "outer",
            contract,
            (
                Task(
                    "inner",
                    contract,
                    Behavior.sequence("inner", (promoted,)),
                ),
            ),
        )
        result = outer.run(1)
        self.assertTrue(result.ok)
        self.assertEqual(result.results["inner"].value, [{"value": 2}])


if __name__ == "__main__":
    unittest.main()
