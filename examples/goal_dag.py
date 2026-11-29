"""v0.8.1 goal layer: multi-task DAG with success criteria."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    Behavior,
    Contract,
    FunctionInstruction,
    Goal,
    GoalSuccess,
    Task,
    promote_goal,
)


def sense(value):
    return {"value": value + 1}


def decide(value):
    return {"value": value * 2}


def act(value):
    return {"value": value - 1}


def make_task(name, fn, contract):
    step = FunctionInstruction(fn, contract=contract, name=name)
    return Task(name, contract, Behavior.sequence(name, (step,), contract=contract))


def main() -> None:
    contract = Contract(
        "pick-and-place",
        inputs={"value": "int"},
        outputs={"value": "int"},
    )
    sense_task = make_task("sense", sense, contract)
    decide_task = make_task("decide", decide, contract)
    act_task = make_task("act", act, contract)

    # Sequential DAG: sense -> decide -> act
    goal = Goal.sequence("pick-and-place", contract, (sense_task, decide_task, act_task))
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "goal.json"
        first = goal.run(1, session="robot-left", checkpoint=checkpoint)
        print("sequential:", first.to_dict()["value"], "ok:", first.ok)
        resumed = goal.run(99, session="robot-left", checkpoint=checkpoint, resume=True)
        print("resumed:", resumed.to_dict()["value"], "ok:", resumed.ok)

    # Parallel QUORUM: at least two of three independent tasks must succeed.
    parallel = Goal.parallel(
        "quorum-demo",
        contract,
        (make_task("inc", lambda value: {"value": value + 1}, contract),
         make_task("double", lambda value: {"value": value * 2}, contract),
         make_task("neg", lambda value: {"value": -value}, contract)),
        success=GoalSuccess.quorum(2),
    )
    result = parallel.run(3, session="robot-right")
    print("quorum:", result.to_dict()["value"], "ok:", result.ok)

    promoted = promote_goal(goal, strict=True)
    print("promoted:", promoted.name, "as reusable instruction")


if __name__ == "__main__":
    main()
