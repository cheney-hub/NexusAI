# RFC-0001 Architecture

Status: accepted; implemented incrementally in 0.1–0.8.1, simplified in 1.0.0.

## Summary

Stable core, plugins, graph runtime. NexusAI is an adapter-and-orchestration
layer: it must remain runnable with zero mandatory third-party dependencies
while allowing heavyweight VLA/WAM models and distributed trainers to be
connected through explicit interfaces.

## Stable contracts

These APIs are compatibility boundaries:

- `Graph.add_node/connect/validate/describe/run`, with `run(inputs, ctx, runtime)`
- `Node.step(inputs, ctx)` and `FunctionNode(fn)` calling `fn(**inputs)`
- `LocalRuntime.execute(node, inputs, ctx)`
- `VLAModel.infer`, `VLARegistry.register/load/list/is_slot`
- `ActionChunk.next/len/bool/reset`
- `PPO.learn/update`, `PPOEngine.update/save/load` and transition keys
- `TARGET_BACKENDS` status values (`slot`, `planned`)

## Extensions added in 0.6

### WAM composition

`nexus.wam` adds `FuturePredictor`, `ActionExpert`, `WorldActionModel`,
`ComposedWAM`, `WAMPrediction` and seven `WAMProgram` names. The four VLA slots
and five WAM slots stay slots: registration, not bundling, upgrades them.

### Real-time chunking

`TemporalEnsembler` blends overlapping chunks; `AsyncPrefetcher` runs slow
inference ahead of execution; `RealtimePolicy` composes them. The 0.5
`ActionChunk` semantics are unchanged.

### Parallel execution

`Graph.levels()` exposes dependency layers. A runtime may implement
`execute_graph(graph, inputs, ctx, execute_node)`; `ClusterRuntime` uses a
thread pool and preserves error wrapping via the supplied callback. Nodes and
adapters therefore do not need to be picklable. This is an in-process scaling
primitive, not a claim of multi-node distribution.

### Learning hooks

`GRPO` accepts the same transition mappings as `PPOEngine`, groups trajectories,
computes group-relative advantages, applies a clipped surrogate with a KL
penalty, and exposes `learn()`, `save()` and `load()`.
`ParallelRollout`/`RolloutWorker` provide actor/rollout/env worker separation
at the learning layer and emit flat transitions.

### Plugins and capabilities

`BackendSpec` gained defaulted `capabilities` and `programs` fields.
`nexus.plugins` discovers `nexus.vla` and `nexus.wam` entry points across
Python 3.9–3.13. Discovery is opt-in so default registries stay deterministic.

## Extensions added in 0.7

### Contract-first layer

A typed layer sits above the graph substrate without altering it:
`StateStore`/`InMemoryStateStore` for session-scoped latent state,
`ChunkExecutionPolicy`/`ChunkDecision` for real-time chunk execution,
`CapabilitySet`/`negotiate()` for adapter and runtime negotiation,
`Runtime`/`RuntimeCapabilities`/`RuntimeRegistry` for external backends, and
`nexus.checkpoint` for atomic, migratable resume state. All are opt-in and
standard-library only.

### Public compatibility rules

New APIs may only append: no removed signatures, no changed defaults on
existing parameters, no new mandatory dependencies, dataclass fields require
defaults, and legacy checkpoints must remain readable. In particular:
`Graph.run()`, `Trainer.fit()`, `PPO.learn()` and `PPOEngine` keep their v0.5
behavior; `WAMProgram.ALL` and the unkeyed fast-mode path remain compatible via
the default session and `latent_fallback=True`.

### Runtime boundary

External runtimes use `Graph.node_inputs(name, outputs)` and optional
`Node.spec()` instead of `Graph._incoming`. `ClusterRuntime(mode=...)` resolves
non-thread modes through `RuntimeRegistry`; thread mode stays the default.

## Extensions added in 0.8

### Semantic plan layer

`nexus.contracts` and `nexus.plan` add an opt-in role model:
`Contract`/`FieldSpec`/`Effect`/`QoS` describe boundaries,
`Instruction` is a typed leaf, `Action` is an ordered chain, `Behavior` is a
serial/parallel topology, and `Task` adds retry/deadline policy, hierarchical
sessions and checkpoint resume. `promote_task(strict=True)` lifts a Task to an
Instruction only when its boundary is closed. `nexus.observability` supplies
`ExecutionEnv`, `SessionScope` and `EffectLedger` through the existing `ctx`.

### Compile-once execution

`PlanCompiler` / `CompiledPlan` flatten all roles into a single `Graph` with a
stable digest. `CompiledPlan.run()` negotiates capabilities before execution
and delegates to `Graph.run(runtime=...)`. No new DAG engine, workflow server
or mandatory dependency is introduced.

### Safe resume boundary

Checkpoints are written at Task and Goal boundaries. They contain the plan
digest, completed node names, JSON-safe outputs, session state and effects.
Replay skips completed nodes; resuming unguarded physical side effects is
rejected. Retry/replay policy is deliberately excluded from the digest so
switching replay modes does not invalidate a checkpoint.

## Extensions added in 0.8.1

### Goal-level coordination

`nexus.plan.Goal` coordinates multiple `Task` objects with a task-level DAG and
a success policy (`all` / `any` / `quorum(k)` / custom predicate). It compiles
to the same `Graph`: task nodes call `Task.run()`, a join node evaluates the
success policy, and task-to-task edges project the business value out of a
`TaskResult`. Individual task failures are captured as results rather than
aborting the graph, which makes `any` and `quorum` meaningful.

### Nested scope and recursion

Goal sessions nest as `root/goal/attempt-N/task`, isolating task state and
checkpoints. `promote_goal(strict=True)` lifts a Goal to an `Instruction` when
its contract and all member task effects are guarded, closing the
`Instruction → Action → Behavior → Task → Goal → Instruction` recursion.
Goal checkpoints store a task-level cursor and replay safely.

## Simplification in 1.0.0

### Semantic model

The v0.8 role chain is replaced by three concepts: `Instr`, `Plan` and `Job`.
`Action`/`Behavior` are aliases of `Plan`; `Task`/`Goal` are parameterisations
of `Job`. `compile_plan()` replaces `PlanCompiler`, and `promote()` replaces
`promote_task()`/`promote_goal()`. All old names resolve lazily through the
package facade, but no duplicate implementation is retained.

### Infrastructure

Runtime, VLA and WAM share one generic `Registry`. `nexus.capabilities` is the
single authority for capability and backend metadata; `nexus.backends` is a
shim. `nexus.state` owns session/state/effect context; `nexus.observability`
is a shim. Checkpoint envelope logic lives only in `nexus.checkpoint`.

### Learning and real-time control

`Policy` is the single PPO/GRPO engine; `PPO`, `PPOEngine` and `GRPO` are thin
factories. `ChunkPolicy` is the single real-time chunk state machine;
`RealtimePolicy` is an alias. Legacy checkpoint payloads remain readable, but
the pseudo-concurrent prefetch path and duplicate rollout workers are removed.

### Compatibility policy change

0.1–0.8.1 treated every addition as append-only. 1.0 is an explicit breaking
release: public Python names may be aliases and CLI demo commands are removed.
Graph, Node, transition-dict and backend-status contracts remain stable. The
acceptance line is still the full `unittest` suite on Python 3.9–3.13.

## Non-goals

- Bundling VLA/WAM weights, GPU kernels or robot drivers.
- Replacing PyTorch/JAX/FSDP training at scale.
- Changing the synchronous `Graph.run()` contract or breaking checkpoints v1/v2.
- saga compensation, distributed transactions and RACE joins: these need
  explicit cancellation and resource ownership semantics first.

## Verification

Every accepted extension must be covered by `unittest`, exercised through the
CLI or an example, and validated on Python 3.9–3.13 in CI.
