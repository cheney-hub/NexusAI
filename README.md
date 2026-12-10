# NexusAI

**One thin execution layer for agents, robots, VLA and WAM adapters.**

Build once. Train anywhere. Deploy everywhere.

English · [简体中文](README.zh-CN.md)

[![tests](https://github.com/cheney-hub/NexusAI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/cheney-hub/NexusAI/actions/workflows/tests.yml)
[![Python 3.9–3.13](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB)](pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/nexusai-runtime)](https://pypi.org/project/nexusai-runtime/)

NexusAI is not another model. It is the small runtime between your
vision-language-action models, world-action models, reinforcement-learning
loops and real deployments: one typed instruction, one plan graph, one job
lifecycle, one graph runtime.

Zero mandatory dependencies · stdlib only · Python 3.9+ · MIT

## 30-second demo

```bash
git clone https://github.com/cheney-hub/NexusAI.git
cd NexusAI
python -m pip install -e .
python examples/quickstart.py
```

Real output from the demo:

```text
graph.run(): {'inc': 3, 'scale': 30}
trainer.fit(): mse 33.0000 -> 0.000000
  predict([5]): 11.0
ppo.learn(): greedy accuracy 33% -> 67%
vla registry: ['gr00t', 'lingbot-vla', 'openvla', 'pi0', 'toy-vla']
graph.run() with VLA policy: {'policy': 5}
```

No model download, no GPU, no service to start. The adapters that need weights
or a robot are explicit slots; everything else runs offline.

## Why NexusAI

- **One semantic model instead of five.** `Instr` + `Plan` + `Job` replace the
  overlapping `Action` / `Behavior` / `Instruction` / `Task` / `Goal` stack.
- **Swap models without rewriting the loop.** VLA and WAM backends are adapter
  slots; `openvla`, `pi0`, `gr00t`, `cosmos3` and friends are catalogued names,
  not hard-coded imports.
- **Failures are part of the runtime.** Retries, checkpoints, resume, parallel
  joins and capability negotiation are in the execution path, not in examples.
- **Small by construction.** Core is stdlib-only. PyTorch, NumPy, Gymnasium,
  robot drivers and model weights stay optional and external.

## What it is and is not

| NexusAI is | NexusAI is not |
| --- | --- |
| A thin execution layer for agent / robotics code | Another foundation model or weight bundle |
| A typed `Instr` → `Plan` → `Job` model | A replacement for your VLA or WAM |
| Adapter slots with explicit `slot` / `planned` status | Pretend support for backends that do not exist yet |
| A pure-Python PPO/GRPO reference engine | A distributed training framework |
| A local / thread graph runtime with injection points | A multi-node scheduler or robot driver |
| Checkpoints, retries and resume at `Job` boundaries | RACE, saga compensation or distributed transactions |

## Install

```bash
python -m pip install nexusai-runtime
```

Or from source:

```bash
git clone https://github.com/cheney-hub/NexusAI.git
cd NexusAI

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

python -m pip install -e .
# Optional: Gymnasium environments
python -m pip install -e ".[gym]"
```

## Core model

```text
Instr  (typed callable leaf)
  ↓
Plan   (steps + Bind edges; sequence/parallel topology)
  ↓
Job    (compile + run + retry + checkpoint + nested sessions)
  ↓
Graph  (one runtime: Local / Cluster / injected)
```

```mermaid
flowchart LR
    I["Instr<br/>typed callable"] --> P["Plan<br/>steps + Bind"]
    P --> J["Job<br/>run · retry · resume"]
    J --> G["Graph Runtime<br/>Local / Cluster / injected"]
```

```python
from nexus import FunctionInstr, Contract, Job, Plan, Success, promote

contract = Contract(
    "calc", inputs={"value": "int"}, outputs={"value": "int"}
)
inc = FunctionInstr(lambda value: {"value": value + 1}, contract=contract, name="inc")
double = FunctionInstr(lambda value: {"value": value * 2}, contract=contract, name="double")

plan = Plan.sequence("calc", (inc, double), contract=contract)
job = Job("calc", contract, plan=plan)
print(job.run(2).value)  # {'value': 6}

# A Job with children is the former Goal: same scheduler, success policy only.
left = Job("left", contract, plan=Plan.sequence("left", (inc,), contract=contract))
right = Job("right", contract, plan=Plan.sequence("right", (double,), contract=contract))
goal = Job.parallel("pick", contract, (left, right), success=Success.all())
print(goal.run(1).ok)  # True

closed = promote(job, strict=True)  # reusable Instr only when the boundary is closed
```

Key rules:

- `Contract.capabilities` are requirements; instruction `capabilities=` are
  provided capabilities. Negotiation happens before execution.
- `SessionScope` gives hierarchical sessions such as `robot-a/pick/attempt-2`.
- Checkpoints are written at `Job` boundaries; resume skips completed nodes and
  rejects unguarded side effects.
- `Success.all()`, `any()`, `quorum(k)` and `when(predicate)` are the only join
  policies. RACE, saga compensation and distributed transactions are non-goals.
- `compile_plan(obj)` compiles an `Instr`, `Plan` or `Job` to one `Compiled`
  view with a stable digest.

## CLI

v1 has only two commands. Demo/inspection commands were removed; use the Python
API for composition and inspection.

```bash
nexus check                       # dependency-free installation check
nexus check --json                # machine-readable result
nexus train --env toy --episodes 200 --steps 1 --out policy.json
nexus train --algo grpo --env toy --episodes 20 --group-size 4
nexus train --env gym:CartPole-v1 --episodes 100 --steps 200
nexus train --env toy --policy mlp --hidden 32 --hidden 16
```

`--algo` selects one shared `Policy` engine in `ppo` or `grpo` mode.
`--policy mlp` enables the small pure-Python network; `linear` is the default.

## Graph runtime

```python
from nexus import FunctionNode, Graph

graph = Graph("arithmetic")
graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
graph.add_node(FunctionNode(lambda inc: inc * 10, name="scale"))
graph.connect("x", "inc", key="x")
graph.connect("inc", "scale", key="inc")

print(graph.run({"x": 2}))         # {'inc': 3, 'scale': 30}
print(graph.describe()["order"])   # ['inc', 'scale']
```

`LocalRuntime` is synchronous; `ClusterRuntime` (alias `ThreadRuntime`) uses a
process-local thread pool. Multi-node backends are injected through
`graph.run(runtime=...)`.

## Learning

```python
from nexus import Policy

policy = Policy(n_actions=3, mode="ppo", hidden_sizes=(32,), seed=7)
stats = policy.learn(env, episodes=200, max_steps=200)  # env: Nexus or Gymnasium-compatible
policy.save("policy.json")
```

`PPO`, `PPOEngine` and `GRPO` remain as thin compatibility factories over the
single `Policy` engine. `Trainer.fit()` stays as the minimal SGD baseline.
`GymEnvAdapter` preserves Gymnasium's native `(obs, info)` / 5-value step API;
`terminated` and `truncated` are handled separately.

## VLA and WAM adapters

VLA names and WAM names are adapter slots, not bundled model weights. Register a
factory to upgrade a slot to a real backend.

```python
from nexus import (
    ComposedWAM, FunctionActionExpert, FunctionFuturePredictor,
    HTTPVLAModel, VLARegistry, WAMProgram, WAMRegistry,
)

vla = VLARegistry()
vla.register("openvla", lambda: HTTPVLAModel("http://127.0.0.1:8000/act"))

future = FunctionFuturePredictor(lambda obs, **kw: {"latents": [1.0, 0.5]})
action = FunctionActionExpert(lambda obs, **kw: [[0.8, 0.2]])
wam = ComposedWAM(future, action, progressive_steps=(2, 4))
prediction = wam.predict({"image": [[0]]}, program=WAMProgram.JOINT)

print(VLARegistry().list())  # ['gr00t', 'lingbot-vla', 'openvla', 'pi0']
print(WAMRegistry().list())  # ['cosmos3', 'fast-wam', 'lawam', 'long-wam', 'openwam']
```

`ChunkPolicy` is the single real-time chunk state machine; `RealtimePolicy` is
its compatibility alias. `AsyncPrefetcher` is deliberately single-worker.

## Backend status

Source: `nexus.capabilities.TARGET_BACKENDS`; `tests/test_backends.py` checks
that documentation and code stay aligned.

| Backend | Category | Status |
| --- | --- | --- |
| LingBot-VLA | VLA | `slot` |
| OpenVLA | VLA | `slot` |
| π0 | VLA | `slot` |
| NVIDIA GR00T | VLA | `slot` |
| OpenWAM | WAM | `slot` |
| Fast-WAM | WAM | `slot` |
| NVIDIA Cosmos 3 | WAM | `slot` |
| LaWAM | WAM | `slot` |
| Long-WAM | WAM | `slot` |
| RLinf | Training | `planned` |
| LeRobot | Robotics | `planned` |
| IsaacLab | Simulation | `planned` |

`slot` means discoverable and loadable; without a registered real factory,
`infer()` / `predict()` raises a clear error. It does **not** mean bundled
weights. `planned` means no backend adapter exists yet.

## Compatibility

The canonical `__all__` contains about 25 names. Older top-level imports keep
working through PEP 562 lazy resolution, e.g. `Task`, `Goal`, `Action`,
`Behavior`, `Instruction`, `FunctionInstruction`, `promote_task`, `promote_goal`,
`PlanCompiler`, `ExecutionPolicy`, `RetryPolicy` and `RealtimePolicy`. The old
CLI demo commands are gone.

## Verification

```bash
python -m unittest discover -s tests -v
python -m nexus.cli check
python examples/quickstart.py
python examples/plan_task.py
python examples/goal_dag.py
python examples/gym_ppo.py --episodes 3 --steps 5
python -m build
python -m twine check dist/*
```

CI runs the unit suite on Python 3.9–3.13 and one `extras` job for Gym,
examples, packaging and a wheel install smoke test.

## Docs

- [RFC-0001: architecture](docs/rfc/RFC-0001-Architecture.md)
- [ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [实现说明](docs/IMPLEMENTATION_NOTES.md)
- [Releasing](docs/RELEASING.md)
- [CHANGELOG.md](CHANGELOG.md)

## Contributing

Issues and pull requests are welcome. Start with
[CONTRIBUTING.md](CONTRIBUTING.md); the short version is: keep the core
stdlib-only, target Python 3.9+, add a regression test, and do not claim
backend support beyond its declared `slot` / `planned` status.

## A star helps

NexusAI is a small, single-maintainer project. If this runtime saves you time,
a star makes it easier for other robotics and agent developers to find it. ⭐

## License

MIT. See [LICENSE](LICENSE).
