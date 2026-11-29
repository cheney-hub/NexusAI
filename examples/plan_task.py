"""v0.8 semantic plan layer: instruction -> action -> behavior -> task."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus import (  # noqa: E402
    Action,
    Behavior,
    Contract,
    Effect,
    ExecutionPolicy,
    FunctionInstruction,
    QoS,
    Task,
    promote_task,
)


def perceive(value):
    return {"features": [value]}


def decide(data):
    return {"value": data["features"][0] + 1}


def main() -> None:
    sense_contract = Contract(
        "perceive",
        inputs={"value": "int"},
        outputs={"features": "list"},
        capabilities=("demo.instruction",),
    )
    decide_contract = Contract(
        "decide",
        inputs={"features": "list"},
        outputs={"value": "int"},
        capabilities=("demo.instruction",),
    )
    task_contract = Contract(
        "pick-demo",
        inputs={"value": "int"},
        outputs={"value": "int"},
        effects=(Effect("send_command", target="arm-left", idempotency_key="pick-demo-1"),),
        qos=QoS(idempotency="key"),
        capabilities=("demo.instruction",),
    )

    sense = FunctionInstruction(
        perceive, contract=sense_contract, name="perceive", capabilities=("demo.instruction",)
    )
    decide_step = FunctionInstruction(
        decide, contract=decide_contract, name="decide", capabilities=("demo.instruction",)
    )
    action = Action.sequence("perceive-decide", (sense, decide_step))
    behavior = Behavior.sequence("pick", (action,), contract=task_contract)
    task = Task("pick-demo", task_contract, behavior)
    resumable = Task(
        "pick-demo",
        task_contract,
        behavior,
        policy=ExecutionPolicy(replay="from_checkpoint"),
    )

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "pick.json"
        first = task.run(1, session="robot-left", checkpoint=checkpoint)
        print("first run:", first.to_dict()["value"], "nodes:", first.completed)
        resumed = resumable.run(99, session="robot-left", checkpoint=checkpoint)
        print("resumed run:", resumed.to_dict()["value"], "attempt:", resumed.attempt)

    promoted = promote_task(task, strict=True)
    composite = Task(
        "composite", task_contract, Behavior.sequence("composite", (promoted,))
    )
    print("promoted task as instruction:", composite.run(4).value)


if __name__ == "__main__":
    main()
