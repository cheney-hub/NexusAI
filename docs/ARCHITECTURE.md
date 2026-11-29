# Integrated Architecture (v1.0)

NexusAI is not another model. It is the thin adapter-and-orchestration layer
that connects VLA models, WAMs, RL, agent systems and real deployment targets —
**Build Once. Train Anywhere. Deploy Everywhere.**

v1.0 is a deliberate breaking simplification. The v0.8 five-role semantic
model is replaced by three roles; the number of registries, capability
authorities, checkpoint envelopes, policy engines and real-time chunk state
machines is reduced to one each.

```text
VLA / WAM / Agent / Robot adapters
              │
  Instr → Plan → Job                (one semantic model)
              │
     Compiled(Graph)                (one executable view)
              │
  Contract / Capability / State / Checkpoint
              │
      Node / FunctionNode
              │
     Graph.run() / Graph.levels()
              │
  Runtime (Local / Cluster thread pool / injected external runtime)
              │
        Policy (ppo | grpo)
```

## One semantic model

- `Instr` is a typed I/O leaf. `FunctionInstr` adapts a callable;
  `NodeInstr` adapts an existing `Node` or callable node.
- `Plan` is the only graph builder. Topology is expressed as `steps` plus
  `Bind` edges; `sequence()` and `parallel()` are convenience constructors.
  `Action` and `Behavior` were aliases of this class in v0.8 and are now
  compatibility shims.
- `Job` is the only lifecycle executor. It compiles a `Plan` into a `Graph`,
  then applies retry, deadline, nested sessions, checkpoint resume and
  promotion guards. A `Job` without children is the old `Task`; a `Job` with
  children and a `Success` policy is the old `Goal`.
- `Success` supports `all`, `any`, `quorum(k)` and a custom predicate. RACE,
  saga compensation and distributed transactions remain non-goals because the
  thread-pool runtime cannot cancel running work.
- `compile_plan(obj)` turns any `Instr`, `Plan` or `Job` into one immutable
  `Compiled` view with a stable digest. `promote(job, strict=True)` lifts a
  closed boundary back into an `Instr`.

The important property is still **semantic layering, flat execution**: no
second DAG engine, workflow server or mandatory dependency is introduced.

## One infrastructure layer

- `nexus.registry.Registry` / `SlotRegistry` is the generic registry used by
  runtime, VLA and WAM. Plugin discovery and slot status live in one place.
- `nexus.capabilities` is the single authority for capability names, backend
  metadata and negotiation. `nexus.backends` is a re-export shim.
- `nexus.state` owns `SessionScope`, `StateStore`, `ExecutionEnv` and
  `EffectLedger`; `nexus.observability` is a re-export shim.
- `nexus.checkpoint` owns the checkpoint envelope, migrations and atomic JSON
  storage. Task/Goal duplicate envelope code is gone.
- `nexus.core` keeps `Graph`, `Node` and typed errors. `ClusterRuntime` is an
  in-process thread pool; multi-node execution must be injected through
  `graph.run(runtime=...)`.

## One learning and real-time implementation

- `nexus.learning.engine.Policy` is the single PPO/GRPO engine. `mode=` picks
  the objective, `advantage=` picks GAE/MC/group advantages. `PPO`,
  `PPOEngine` and `GRPO` are thin compatibility factories.
- `Trainer.fit()` remains the minimal SGD baseline; `ParallelRollout` and
  `GymEnvAdapter` are kept while unused worker/render shells were removed.
- `nexus.wam.ChunkPolicy` is the only real-time chunk state machine;
  `RealtimePolicy` is an alias. `AsyncPrefetcher` is strictly single-worker,
  which fixes the previous fake concurrency and broken state restore.
- VLA uses one `Slot` model and one `VLARegistry`. WAM composition still uses
  `FuturePredictor`, `ActionExpert`, `WAMProgram` and `WAMPrediction`.

## End-to-end examples

`examples/pipeline.py`:

```text
reset → policy (VLA adapter) → env_step → update (Policy.update)
```

`examples/plan_task.py` and `examples/goal_dag.py`:

```text
Contract → Instr → Plan → Job → checkpoint/resume → promoted Instr
```

`examples/wam_composed.py`:

```text
observation → future/action branches → chunks → ChunkPolicy decision
```

`examples/parallel_runtime.py`:

```text
[left ∥ right] → sum        rollout → flat transitions → Policy.update()
```

## Target backends

The catalog is defined by `nexus.capabilities.TARGET_BACKENDS`; tests check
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

`slot` means discoverable and loadable, but not bundled with weights or
drivers. `planned` means no adapter exists yet.

## Operator surface

```bash
nexus check [--json]
nexus train --algo ppo|grpo --env toy|gym:<id> ...
```

Demo/inspection commands (`describe`, `backends`, `wam`, `plugins`, `plan`,
`goal`, `grpo`) were removed in v1.0. CI keeps Python 3.9–3.13 unit tests and
one `extras` job for Gym, examples and packaging.

## Design constraints

1. Core is stdlib-only; `dependencies = []`. Optional extras are limited to
   `gym` and packaging tools.
2. Do not present placeholders as implementations. `slot` and `planned` are
   explicit states.
3. Failures are diagnosable: node/stage metadata plus chained exceptions.
4. Every public capability has an executable test;
   `python -m unittest discover -s tests` is the acceptance line.
5. Compatibility is provided by thin shims, never by duplicate engines.

## Known boundaries

- VLA/WAM slots are not model implementations; real weights and drivers stay
  external.
- RLinf, LeRobot and IsaacLab are planned integrations.
- `ClusterRuntime` is a process-local thread pool, not multi-node execution.
- `Policy` is a compact stdlib implementation, not FSDP/Ray-scale training.
- No cancellation, saga compensation, RACE joins or distributed transactions.
