# Implementation notes

This file records the external sources consulted for the `0.5.0` usability
pass and the `0.6.0` WAM/scalability pass, plus the concrete implementation
decisions that followed. It is intended to keep the repository honest about
what is implemented versus what is only an adapter slot.

## Sources consulted (2026-11-29)

| Topic | Primary source | What we took from it |
| --- | --- | --- |
| Gymnasium Env API | https://gymnasium.farama.org/api/env/ | `reset()` returns `(obs, info)`; `step()` returns `(obs, reward, terminated, truncated, info)`; seed belongs on `reset()`. |
| Gymnasium migration guide | https://gymnasium.farama.org/v1.3.0/introduction/migration_guide/ | `done` must be split into `terminated` and `truncated`; value bootstrapping should stop only on natural termination. |
| Gymnasium 1.4 release notes | https://gymnasium.farama.org/gymnasium_release_notes/index.html | Environments must return fresh observation/info objects; adapter returns copies. |
| Stable-Baselines3 PPO | https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html | GAE, `normalize_advantage=True`, `clip_range`, `ent_coef`, minibatch sanity checks. |
| The 37 Implementation Details of PPO | https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details | Normalize advantages per minibatch, not only per rollout; avoid random minibatches that skip data. |
| Python Packaging Guide / PEP 639 | https://packaging.python.org/en/latest/guides/writing-pyproject-toml/ | SPDX `license = "MIT"`, `license-files`, `project.urls`, modern setuptools build requirement. |
| OpenVLA deployment server | https://github.com/openvla/openvla/blob/main/vla-scripts/deploy.py | Official REST payload `{"image", "instruction", "unnorm_key"}` and response `{"action"}`. |
| Physical Intelligence openpi | https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md | Real π0 inference uses an observation mapping and returns an action chunk under `actions`. |
| NVIDIA Isaac GR00T | https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/policy.md | Production inference uses a policy server and embodiment-tagged observations; weights and gated backbones are external. |

## Decisions

### 1. Native Gymnasium API, not just legacy compatibility

`GymEnvAdapter` now exposes the 5-value step API and `(obs, info)` reset API.
`PPO.learn()` accepts both modern and legacy environments. A transition stores
`terminated` and `truncated` separately:

- `terminated=True` → no bootstrap from the next state
- `truncated=True` → episode ends for the loop, but the next state still has value

This follows the Gymnasium migration guide and fixes a real bias in the old
implementation, which treated every `done` as a terminal state.

### 2. PPO details that matter in practice

`PPOEngine` now includes:

- Generalized Advantage Estimation already present in `0.4.0`
- per-minibatch advantage normalization (disabled for size-1 batches to avoid
  zeroing every update)
- entropy bonus (`ent_coef`, default `0.0` to match SB3)
- deterministic sequential minibatches so every transition is used
- stats for `mean_advantage`, `advantage_std` and truncation count
- CLI/example defaults tuned on `CartPole-v1` (`lr=0.01`, `epochs=10`,
  `value_lr=0.0005`, `ent_coef=0.01`); a 50-episode smoke run reached an
  average return above 100 and occasionally the 200-step time limit

### 3. Optional non-linear policy without mandatory dependencies

`MLPPolicy` is a small pure-Python `tanh` + softmax network with manual
backpropagation. Enable it with `PPOEngine(..., hidden_sizes=(32,))` or
`nexus train --policy mlp`. Linear policies remain the default for backward
compatibility and fast smoke tests.

This is not a replacement for PyTorch/JAX at scale. It exists so a clean
install can train a non-linear policy with zero mandatory third-party
packages.

### 4. Real VLA adapters are external by design

The four VLA names remain `slot` in `nexus.backends`. Bundling 7B model weights
or GPU runtimes would violate the zero-dependency promise and would be fake
unless the upstream model is actually configured.

What is real in `0.5.0` is the connection layer:

- `HTTPVLAModel` is a working stdlib-only client for the official OpenVLA REST
  contract and compatible endpoints.
- `ActionChunk` consumes multi-step action chunks returned by openpi/GR00T-style
  policies.
- Users can register that client under any built-in slot name, e.g.
  `registry.register("openvla", lambda: HTTPVLAModel(...))`.

π0 WebSocket and GR00T ZMQ clients still require their upstream packages and
servers; NexusAI deliberately does not fake them.

### 5. Packaging metadata

`pyproject.toml` now uses PEP 639 SPDX metadata (`license = "MIT"` plus
`license-files`), declares project URLs, requires `setuptools>=77` at build
time, and keeps Python 3.9–3.13 compatibility.

## Sources consulted for 0.6.0 (2026-11-29)

| Topic | Primary source | What we took from it |
| --- | --- | --- |
| OpenWAM | https://openwam.stanford.edu/ and https://github.com/OpenWAM/OpenWAM | Composable Mixture-of-Transformers programs: joint, video→action, action→video, decoupled, plus IDM/FDM views. Encoded as `WAMProgram` and `ComposedWAM`. |
| DreamZero | https://arxiv.org/abs/2602.15922 | Joint video-action diffusion and cross-embodiment generalization justify keeping future and action branches explicit rather than hard-wiring one backbone. |
| Efficient-WAM | https://arxiv.org/abs/2606.10040 | Compact future branch for low-latency chunk inference; motivates latent/fast mode and low-cost future heads. |
| Faster-WAM | https://arxiv.org/abs/2608.02365 | Single-layer action expert and world-model-centric design; action experts are separate adapters. |
| HiLo-WAM | https://arxiv.org/abs/2611.05023 | Sparse long-horizon + dense local streams and progressive inference; encoded as `progressive_steps` with `previous` forwarding. |
| G0.7 | https://arxiv.org/abs/2611.31822 | Long context and a fast mode with short action chunks; motivates cached latents and `program="fast"`. |
| WorldBridge / AG-WAM / VITA-WAM | https://arxiv.org/abs/2610.40748 , https://arxiv.org/abs/2611.32722 , https://arxiv.org/abs/2611.31195 | Separate video/action experts, attention guidance and deterministic action flow all reinforce the branch abstraction; no fake weights are bundled. |
| Real-Time Chunking | https://www.pi.website/research/real_time_chunking | Overlapping chunks must be temporally blended while the next slow inference runs; implemented by `TemporalEnsembler`, `AsyncPrefetcher` and `RealtimePolicy`. |
| RLinf (OSDI26) | https://www.usenix.org/system/files/osdi26-yu-chao.pdf and https://github.com/RLinf/RLinf | Unified actor/rollout/env workers and collocated/disaggregated/hybrid placement; implemented as an in-process worker pool hook (`ParallelRollout`) with an external-runtime injection point. |
| LeRobot v0.7.0 | https://huggingface.co/blog/lerobot/lerobot-release-v070 | Remote inference, action chunks, FSDP/DCP scaling and WAM examples confirm that NexusAI should stay an adapter/runtime layer, not a bundled model stack. |
| IsaacLab RL post-training | https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/rl_examples.html | Action chunks across resets and YAML-configured PPO/GRPO/SAC; reinforces transition-format compatibility and chunk persistence. |

## Decisions for 0.6.0

### 1. WAM is an interface, not a bundled model

`nexus.wam` defines `FuturePredictor`, `ActionExpert`, `WorldActionModel` and
`ComposedWAM`. A backend can implement one or both branches and register a
factory. The seven `WAMProgram` values make the interaction graph explicit:

- `joint` / `video_then_action`: future conditions the action expert
- `action_then_video`: action expert runs first, future is conditioned on it
- `decoupled`: both branches run concurrently in two worker threads
- `idm` / `fdm`: action-only or future-only paths
- `fast`: cached latents skip the expensive future branch

`progressive_steps=(2, 4)` forwards the coarse result as `previous` when the
future predictor accepts it and passes `denoise_steps` only to adapters whose
signature supports it. Observation-only callables keep working unchanged. This
is a control/interface-level implementation of hierarchical inference, not a
diffusion solver.

### 2. Real-time chunking is explicit

`ActionChunk` from 0.5 remains unchanged for compatibility. New code can use
`TemporalEnsembler` to blend overlapping numeric vectors element-wise (or
select the highest-weight discrete action), `AsyncPrefetcher` to overlap slow
model calls with execution, and `RealtimePolicy` to combine both. Only the
standard library is used.

### 3. Parallelism stays picklable-free by default

`ClusterRuntime` uses a thread pool over `Graph.levels()`. This keeps existing
`Node.step(inputs, ctx)` nodes, VLA clients and graph outputs valid without
pickling. A truly distributed multi-node runtime can still be injected via
`Graph.run(runtime=...)` because the new `execute_graph` hook is duck-typed.
`ParallelRollout` mirrors RLinf's worker split at the learning layer and emits
transition dicts that `PPOEngine.update()` already accepts.

### 4. GRPO reuses the existing transition contract

`GRPO` computes returns per trajectory, normalizes scores across a group, and
uses the same clipped surrogate gradient shape as `PPO`. The KL term is the
exact KL gradient of the current categorical policy against a pre-update
snapshot, expressed through logits. It is zero by default when `beta=0` and is
recorded in stats. This is a compact teaching/production-wiring version, not
FSDP-scale distributed training.

### 5. Capabilities and plugins are additive

`BackendSpec` gained `capabilities` and `programs` fields after the existing
fields. `supports()`, `wam_slots()` and `adapter_slots()` expose them to code
and CLI. `nexus.plugins.discover()` handles Python 3.9's dict-style and 3.10+
`select()` entry-point APIs; discovery is opt-in (`VLARegistry.discover_plugins()`
or `WAMRegistry(load_plugins=True)`) so built-in registration stays
deterministic.

## Decisions for 0.7.0

### 1. Contract-first, but Graph remains the substrate

Research on real-time chunking (RTC), composable WAMs and model/runtime
interfaces pointed to the same gap: v0.6 had useful execution primitives but
no explicit contract for sessions, in-flight chunks, backend capabilities or
resume state. v0.7 adds those contracts **above** `Graph.run()` rather than
replacing it. No public signature was removed; dataclasses gained fields with
defaults, and adapters that do not implement the new hooks inherit no-op
`StatefulMixin` behavior.

### 2. State is keyed by session

`ComposedWAM._latents` was a single unkeyed slot, which leaked latent state
between interleaved robot sessions. It is replaced by an injected
`StateStore` keyed by `session=`; `reset()`, `state_dict()` and
`load_state_dict()` make it checkpointable. `latent_fallback=True` preserves
the old "infer without a warm latent" behavior and records the fallback in
`WAMPrediction.metadata`.

### 3. One in-flight chunk, observable fallback

`AsyncPrefetcher.submit()` refuses to overwrite a pending or completed future:
consume with `take()` or drop with `discard()`. It is deliberately a single
in-flight job with one worker; there is no queue, `replace` flag, cancellation
or `max_queue` backpressure API. `TemporalEnsembler.pending()` can be positive
while a future chunk leaves the current tick uncovered, so `coverage()` and
`try_next()` are the safe real-time APIs. `ChunkPolicy` combines the prefetcher
and ensembler with a committed prefix, stale/deadline detection, soft fallback
and a typed `ChunkDecision`; its `fused` field stays `False` because this layer
does not mix chunks from separate models.

### 4. Capability strings are negotiable, not decorative

`CapabilitySet`, `capability_report()` and `negotiate()` unify catalogue
metadata with model/runtime attributes. `require_capabilities=` is checked at
load time. The HTTP VLA adapter no longer claims `action-chunk` unless the
caller explicitly sets `chunked=True` for a verified endpoint. Namespaced
capabilities (`wam.*`, `vla.*`, `runtime.*`) are added alongside legacy strings.

### 5. Runtime boundaries use public contracts

External runtimes previously had to read the private `graph._incoming` field.
They now use `Graph.node_inputs()` and optional `Node.spec()` metadata;
`Graph.describe(include_specs=True, include_digest=True)` provides scheduling
and cache keys. `ClusterRuntime` keeps its thread-pool default but delegates
unknown `mode=` names to the opt-in `RuntimeRegistry`.

### 6. Checkpoints are resumable and atomic

`JsonCheckpointStore` writes to a temporary file and renames it with
`os.replace()`, supports `.gz`, and keeps a migration registry. `PPOEngine` and
`GRPO` persist RNG state plus `steps` / `episodes` counters; legacy v1/v2 files
still load with defaults. This is local-file durability, not distributed
transactional storage.

### 7. What remains external

Native diffusion/video backbones, MoE/MoE-action experts, FSDP/Ray training and
TensorRT deployment are still adapter slots or planned integrations. v0.7 does
not simulate them; it makes their contracts explicit so external packages can
plug in without changing NexusAI's execution core.

## Decisions for 0.8.0

### 1. Semantic roles compile to one graph

The `Instruction → Action → Behavior → Task → Instruction` hierarchy is a
semantic model, not five executors. `PlanCompiler` flattens every role into a
`Graph`; `CompiledPlan.run()` still delegates to `Graph.run()` and the same
local/cluster/injected runtime. This keeps the v0.5-v0.7 core small and avoids
a second DAG engine.

### 2. Capabilities are requirements, not self-certification

`Contract.capabilities` lists what a unit requires.
`FunctionInstruction(capabilities=...)` (or an adapter's `capabilities`
attribute) lists what the backend provides. The two are kept separate so
`negotiate()` can fail before execution. If they were merged, a missing
backend would silently satisfy its own requirement.

### 3. Promotion has a safety valve

`promote_task(strict=True)` refuses a Task whose contract lacks input/output
schemas, termination guarantees, session state or effect guards. This is the
critical boundary for recursion: without it, a Task with hidden world side
effects could be cached/retried as if it were a pure `Input -> Output`
instruction.

### 4. Session paths and effects are first-class context

`ExecutionEnv` carries `SessionScope`, `StateStore`, `CheckpointStore`,
`EffectLedger`, attempt number and deadline through `Graph.run(ctx=...)`.
`InstructionNode` extracts it with `ExecutionEnv.from_ctx()`, so existing
nodes can ignore it while new instructions can opt in without changing the
node signature.

### 5. Checkpoint resume is node-level and guarded

A Task checkpoint stores `plan_digest`, completed node names, JSON-safe
outputs, session state and the effect ledger. `_ResumeRuntime` returns cached
outputs for completed nodes and executes the rest; changing only retry/replay
policy does not invalidate the digest. Resuming a Task with unguarded effects
(idempotency key or compensation missing) raises `PlanValidationError` rather
than replaying physical actions.

### 6. P0 deliberately stops short

Goal scheduling, RACE/QUORUM joins, saga compensation, remote task execution
and a plan registry remain out of scope. They would need cancellation and
resource-conflict semantics that a thread-pool graph cannot honestly provide
yet. The P0 API is deliberately narrow enough to verify end to end.

### 7. Correctness fix carried with the release

`JsonCheckpointStore` opened `.gz` temporary files in text mode before passing
them to `gzip.open()`, which failed on Windows. It now opens a binary temporary
file for compressed checkpoints. Existing plain JSON checkpoints are unchanged.

## Decisions for 0.8.1

### 1. Goal is a role, not a scheduler

`Goal` compiles to the same `Graph` as every other v0.8 role. Its nodes are
`_TaskNode` wrappers that call `Task.run()`, plus a `_GoalJoinNode` that applies
the success policy. There is no new event loop, thread pool or workflow engine;
the existing runtime and injected runtime protocol are unchanged.

### 2. Task failure is data, not a graph error

`_TaskNode` catches task exceptions and turns them into `TaskResult(ok=False)`.
This is what makes `any` and `quorum` policies meaningful: one failed task does
not abort the whole graph before the join node can evaluate the rest. An `all`
goal still reports failure because the join node sees the failed result.

### 3. Task-to-task edges project the business value

A task node emits a `TaskResult`, but downstream tasks are typed against their
`Contract` and need the business `value`. `Goal.compile()` inserts a small
`_task_value` projector node on each task-to-task edge. Edges into the join
node are left unwrapped so the join can inspect every result.

### 4. QUORUM yes, RACE no

`GoalSuccess.quorum(k)` is supported and verified. `RACE` is deliberately not
offered: the current thread-pool runtime cannot cancel an already-running node,
so a "first success wins" policy would falsely imply preemption. Adding RACE
would require explicit cancellation tokens and resource ownership semantics,
which belong to a later release together with saga compensation.

### 5. Nested session paths and goal checkpoints

Goal runs use `SessionScope.root(...).child(goal_name).child("attempt-N")`;
each child task appends its own name. Goal checkpoints carry the goal digest,
task-level cursor, `TaskResult` outputs, state and effects. Retry/replay policy
is excluded from the digest, so switching `replay` modes keeps existing
checkpoints valid. `promote_goal(strict=True)` reuses the task promotion
guards and also scans every member task for unguarded effects.

## Decisions for 1.0.0

### 1. Reduce concepts before adding features

The audit found that `Task.run()` and `Goal.run()` shared most of their
lifecycle code, and that `promote_task()` / `promote_goal()` were near-duplicates.
v1 collapses the five semantic roles into `Instr`, `Plan` and `Job`. A `Job`
with no children is the old Task; a `Job` with children and a `Success` policy
is the old Goal. Compatibility names are aliases resolved lazily, so old code
keeps working without a second implementation.

### 2. One graph builder, one lifecycle boundary

`Plan.compile()` is the only topology compiler. It emits `CompiledFragment`
values consumed by `Job.compile()`, which adds contract capability
negotiation, digesting and `Compiled.run()`. This removes the duplicated
`_ResumeRuntime` wrapping from v0.8: the decorator now delegates scheduling to
the runtime once and wraps node execution exactly once.

### 3. One registry and one capability authority

Runtime, VLA and WAM previously had three similar registries. v1 introduces a
generic `Registry`/`SlotRegistry` and makes `nexus.capabilities` the only place
that defines capability names, backend metadata and negotiation.
`nexus/backends.py` is now a re-export shim. Status labels remain `slot` and
`planned` so the documentation does not overclaim model availability.

### 4. One checkpoint envelope

Task and Goal wrote different but overlapping envelope shapes. v1 keeps one
envelope in `nexus.checkpoint`, with `job`/`success` metadata carried as fields
rather than separate formats. Resume-safety checks now apply to every `Job`,
including multi-child jobs that previously skipped them.

### 5. One policy engine and one chunk state machine

PPO, PPOEngine and GRPO duplicated gradient, return, rollout and checkpoint
logic. They now delegate to one `Policy` engine selected by `mode`. Legacy
checkpoint payloads are still completed on load. WAM's `RealtimePolicy` and
`ChunkExecutionPolicy` were duplicate state machines; v1 keeps `ChunkPolicy`
and aliases the old name. `AsyncPrefetcher` is strictly single-worker because
the previous `workers>1` path was pseudo-concurrency and its state restore used
the wrong field names.

### 6. Cheap facade and narrow CLI

`import nexus` previously loaded dozens of submodules and exposed over 100
names. v1 keeps roughly 25 canonical names in `__all__` and resolves every
other name through PEP 562 `__getattr__`. The CLI keeps only `check` and
`train`; hard-coded demo/inspection commands were removed because they encoded
one particular plan in the command layer. CI follows the same reduction:
unit tests on Python 3.9–3.13 plus one `extras` job for Gym, examples and
distribution checks.

