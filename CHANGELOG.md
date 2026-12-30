# Changelog

## 1.0.1

Post-tag fixes only. `v1.0.0` remains at commit `e591efb`; no history was rewritten.

- Fix canonical import order: `import nexus.runtime.base` no longer fails with a
  circular-import error; `LocalRuntime` is imported lazily inside `Graph.run()`.
- Normalise capability declarations: a bare string is one capability name (not
  one character per name), and `RuntimeCapabilities` objects are accepted by
  `capability_report()` / `negotiate()`.
- Registry negotiation: a concrete adapter registered under a catalogue name is
  checked against its own declared capabilities; catalogue capabilities are
  merged only for built-in adapter slots, so an empty adapter can no longer
  "support" backend features it does not implement.
- Plan execution: live `Job.run()` outputs keep their original Python types
  (tuples, custom objects); JSON flattening now happens only when a checkpoint
  is persisted.
- Wire `migrate()` into `JsonCheckpointStore.load()`; serialisation failures now
  raise `CheckpointError` instead of leaking `TypeError`.
- `ChunkPolicy`: `observe()` now feeds `step()`; failed prefetches are discarded
  and can be resubmitted; sync inference errors reach `fallback=`; kwargs are
  forwarded on the prefetch path.
- Learning checkpoints: preserve GRPO MLP weights, keep the original
  `value_lr=None` sentinel so critic mode does not flip on load, and let
  `Policy.load()` read legacy `nexus-ppo-v1` checkpoints.
- CLI: `--policy linear` stays linear and ignores `--hidden`, `--policy mlp`
  defaults to one 32-unit hidden layer, and `--hidden` is honoured for GRPO as
  well.
- Failed multi-child `Job.run()` now retains partial outputs in its checkpoint.
- `__version__` compares numeric release tuples instead of raw strings.
- `WAM` helper functions now work with positional `obs, **kwargs` callables, as
  used in the README example. Adapter wrappers also filter keywords against the
  wrapped signature, so observation-only callables no longer receive `future`,
  `latents` or progressive `denoise_steps`.
- Plan failures: `any`/`quorum`/custom parallel joins now see a failed child
  instead of the graph aborting first; a failed child is retried on resume
  rather than being replayed from the checkpoint as completed.
- Plan bindings: an explicit `Bind` edge now counts as incoming and is no
  longer shadowed by an automatic `value` edge; named single-input contracts
  keep their mapping when bound explicitly.
- `Policy`: Monte-Carlo returns stop at terminated episode boundaries instead
  of leaking reward into the previous episode.
- Checkpoints: loading non-object JSON and migrations that return a non-mapping
  now raise `CheckpointError`; resume ignores cached failed outputs from older
  checkpoints.
- Capabilities: `supports()` and backend-string reports only consider `slot`
  backends; `planned` entries are no longer advertised as available.
- VLA: `infer_chunk()` filters unsupported keywords, and the HTTP adapter
  accepts a per-call `timeout=`.
- Chunking: `ChunkPolicy.reset()` clears the last action and observation;
  `AsyncPrefetcher` / `RealtimePolicy` reject `workers != 1` explicitly instead
  of silently ignoring the value.
- Release engineering: CI also runs on `v*` tags and smoke-installs the built
  wheel; the package ships `py.typed`; stale queue/fusion docs are corrected.
- Documentation: README now leads with a 30-second offline demo and honest
  capability boundaries; added `CONTRIBUTING.md`, v1.0.0 release notes, a launch
  kit and a social-preview asset.
- Packaging: the distribution is published as `nexusai-runtime` (the import
  package and CLI stay `nexus`); PyPI uploads use Trusted Publishing through
  `.github/workflows/publish.yml`.
- Checkpoint durability: writes fsync both the file and its directory, flush
  gzip streams, and retry transient Windows `os.replace` locks caused by
  antivirus/indexers; temporary files are always cleaned up.
- State stores: reading an unknown session no longer creates an empty session
  entry; effect records ignore unknown future fields and malformed records raise
  `CheckpointError` instead of leaking `TypeError`.
- Prefetching: `AsyncPrefetcher` counts each completed job once even when
  `result()` is read before `take()`, and `ChunkPolicy.prefetch()` replaces an
  unconsumed result, reports `new_chunk`, and refuses overlapping submits.
- HTTP VLA: opt-in retries with jittered exponential backoff (honouring
  `Retry-After` as seconds or an HTTP date, capped) for 429/5xx and transient
  transport/protocol errors, configurable `timeout`/`chunk_size`, bounded error
  bodies, and clear `InferenceError`s for encoding and invalid responses.
  `ActionChunk` is now iterable.
- Learning safety: checkpoint shapes (action rows, feature widths, value
  weights, MLP architecture, RNG/training state) are validated before mutating
  the engine, so a corrupt checkpoint cannot half-load a policy.
- Runtime/chunking performance: WAM decoupled mode runs single-expert programs
  inline instead of spawning a thread pool each tick; `ClusterRuntime` rejects
  `workers < 1`; `Config` validates `deadline` and `checkpoint_every`.
- Diagnostics: `Job.__repr__` never raises when a plan cannot compile, and the
  CLI reports failures as `nexus <command>: <message>` with exit code 1
  (Ctrl-C returns 130) instead of dumping a traceback.

## 1.0.0

- Breaking simplification: the semantic plan layer now has one model,
  `Instr` + `Plan` + `Job`. `Action`/`Behavior` become `Plan`; `Task`/`Goal`
  become `Job` configurations; `compile_plan()` and `promote()` replace
  `PlanCompiler` and `promote_task()`/`promote_goal()`. Old names remain as
  lazy compatibility shims.
- One generic `Registry` is shared by runtime, VLA and WAM; one capability
  authority owns the backend catalog; checkpoint envelope logic has a single
  implementation. Duplicate registries, capability constants and envelope
  helpers were removed.
- One `Policy` engine owns PPO/GRPO updates. `PPO`, `PPOEngine` and `GRPO` are
  thin compatibility factories. Legacy checkpoint payloads remain readable.
- One `ChunkPolicy` owns real-time chunk execution; `RealtimePolicy` is an
  alias. The unreachable fusion/queue branches and pseudo-concurrent
  `AsyncPrefetcher.workers>1` path were removed.
- The CLI is reduced to `check` and `train --algo ppo|grpo`; hard-coded demo
  commands were removed. `import nexus` is lazy: canonical exports stay under
  25 names and load no heavy submodules.
- CI runs unit tests on Python 3.9-3.13 and a single `extras` job for Gym,
  examples and build/twine. Core remains stdlib-only with `dependencies = []`.

## 0.8.1

- Add the `Goal` layer above `Task`: multi-task success criteria
  (`GoalSuccess.all/any/quorum/custom`) and task-level DAG scheduling via
  `Bind` edges. Like every v0.8 role, a Goal compiles to the same `Graph` and
  runs through the existing runtime.
- Add `Goal.sequence()` / `Goal.parallel()` convenience constructors,
  `GoalResult` with per-task results, nested `SessionScope` paths
  (`robot/goal/attempt-N/task`), goal-level checkpoint cursor and resume, and
  `promote_goal(strict=True)` with the same safety guards as `promote_task()`.
- Add capability negotiation before goal execution and safe handling of
  individual task failures: ANY/QUORUM goals can succeed even when some tasks
  fail, because failures are captured as `TaskResult` values rather than
  aborting the graph.
- Add `python -m nexus.cli goal [--describe]`, `examples/goal_dag.py` and
  `tests/test_v08_goal.py`. Extend CI to run the new example and CLI command.
  Bump version to 0.8.1.

## 0.8.0

- Add an optional, stdlib-only semantic plan layer: `Contract`, `FieldSpec`,
  `Effect`, `QoS`, `Instruction`, `FunctionInstruction`, `NodeInstruction`,
  `Action`, `Behavior`, `Task` and `promote_task()`. The five concepts are
  semantic roles compiled to the existing `Graph` / `Runtime`, not five new
  executors; v0.5-v0.7 call paths remain unchanged.
- Add `Contract` validation for typed input/output fields, declarative effects,
  required capabilities and termination guarantees. `FunctionInstruction`,
  `node_as_instruction()`, `model_as_instruction()` and
  `wam_as_instruction()` adapt callables, graph nodes, VLA models and WAM
  models without new mandatory dependencies.
- Add `PlanCompiler` / `CompiledPlan`: sequence, parallel (`all` / `any`),
  explicit `Bind` edges with field projection, stable plan digests and
  pre-execution capability negotiation. Capability requirements and provided
  capabilities are tracked separately so missing backends fail before side
  effects.
- Add hierarchical `SessionScope`, `ExecutionEnv` and `EffectLedger` flowing
  through `Graph.run(ctx=...)`. `Task` adds retry/deadline policy, checkpoint
  cursor, partial-progress replay and resume-safety checks for unguarded side
  effects. `promote_task(strict=True)` only lifts tasks with closed I/O
  schemas, session state and effect guards into reusable instructions.
- Fix `JsonCheckpointStore` gzip writes: temporary files now open in binary
  mode before `gzip.open()`, so `.json.gz` task checkpoints work on Windows.
- Add `nexus plan [--describe]` CLI smoke command for compiled plan inspection.
- Add `examples/plan_task.py` and `tests/test_v08_plan.py` covering compile
  equivalence, parallel joins, promotion guards, capability failure before
  execution, session isolation, checkpoint resume and retry replay. Bump
  version to 0.8.0.

## 0.7.0

- Add a stdlib-only contract-first layer above Graph Runtime: session-scoped
  latent/state stores (`SessionId`, `StateStore`, `InMemoryStateStore`,
  `StatefulMixin`) and `ComposedWAM.reset()` / `state_dict()` /
  `load_state_dict()`. Latents are now keyed by `session=` instead of one
  shared `_latents` slot; `WAMProgram.register()` adds external programs.
- Add `ChunkExecutionPolicy` / `ChunkDecision` with an explicit committed
  prefix, one in-flight chunk, stale/deadline signals, queue backpressure,
  optional fusion and typed fallback provenance.
- Harden `AsyncPrefetcher`: completed unconsumed results are never silently
  overwritten, add `discard()`, `replace()`, failure accessors and counters.
  Harden `TemporalEnsembler` with `coverage()`, `has_gap()`, `try_next()`,
  `next_batch()`, generation tracking and checkpoint hooks.
- Add capability negotiation (`CapabilitySet`, `capability_report()`,
  `negotiate()`, namespaced capability names) and optional `load(...,
  require_capabilities=...)` enforcement. Correct `HTTPVLAModel` so
  `action-chunk` is declared only when the endpoint is explicitly marked
  `chunked=True`.
- Add a runtime protocol and registry (`Runtime`, `RuntimeCapabilities`,
  `RuntimeRegistry`, `runtimes`), `Node.spec()` / `Graph.node_inputs()` and
  `Graph.describe(include_specs=True, include_digest=True)`. `ClusterRuntime`
  no longer reads private graph fields and can delegate to externally
  registered backends.
- Add atomic, migratable JSON checkpoints (`nexus.checkpoint`) with RNG state,
  step/episode counters and legacy v1/v2 compatibility in `PPOEngine` and
  `GRPO`. Structured errors now carry node/stage/retry metadata.
- Add `examples/contract_first.py` and v0.7 tests for state isolation, chunk
  policy correctness, prefetch no-drop behavior, capability enforcement,
  runtime protocol and checkpoint resume. Bump version to 0.7.0; all new APIs
  are additive and v0.5/v0.6 calls remain valid.

## 0.6.0

- Add a composable WAM layer (`nexus.wam`): `FuturePredictor`, `ActionExpert`,
  `ComposedWAM`, seven interaction programs (`joint`, `video_then_action`,
  `action_then_video`, `decoupled`, `idm`, `fdm`, `fast`), structured
  `WAMPrediction`, progressive coarse-to-refine denoising and cached-latent
  fast inference. WAM backends remain adapter slots, not bundled weights.
- Add real-time action chunk execution: `TemporalEnsembler` blends overlapping
  chunks, `AsyncPrefetcher` runs inference in a worker thread, and
  `RealtimePolicy` composes both.
- Implement `ClusterRuntime`: independent graph levels now run concurrently in
  a thread pool. Add `Graph.levels()` and an `execute_graph` runtime hook while
  preserving synchronous `LocalRuntime` behavior.
- Add `ParallelRollout` / `RolloutWorker` and a `RolloutBatch` that feeds
  `PPOEngine.update()` unchanged.
- Implement `GRPO` with group-relative advantages, clipped surrogate, KL
  penalty, `learn()`, CLI and `nexus-grpo-v1` checkpoints.
- Add capability-aware backend metadata (`capabilities`, `programs`), WAM
  slots, `supports()` / `wam_slots()` / `adapter_slots()`, and opt-in plugin
  discovery via the `nexus.vla` / `nexus.wam` entry-point groups.
- Add `nexus wam`, `nexus plugins` and `nexus grpo` CLI commands; `nexus
  backends` can filter by category and capability.
- Add examples (`wam_composed.py`, `parallel_runtime.py`, `grpo_bandit.py`) and
  tests covering WAM composition, chunking, async prefetch, parallel graph
  execution, rollout workers, GRPO and plugin discovery.
- Bump version to 0.6.0 and document the research-to-code decisions in
  `docs/IMPLEMENTATION_NOTES.md`.

## 0.5.0

- Support the native Gymnasium API: `(obs, info)` reset and 5-value step with
  separate `terminated` / `truncated` handling during GAE bootstrapping.
- Add per-minibatch advantage normalization, entropy bonus and richer training
  stats to `PPOEngine`; checkpoints are now v2 and can still read v1 files.
- Add a zero-dependency `MLPPolicy` (`PPOEngine(..., hidden_sizes=(32,))` and
  `nexus train --policy mlp`).
- Add `HTTPVLAModel` and `ActionChunk` for real REST VLA services, plus an
  OpenVLA HTTP example.
- Modernise packaging metadata to PEP 639 / SPDX and add project URLs.
- Add implementation notes with the primary sources behind these choices.
- Pin CI to `ubuntu-24.04` so Python 3.9 remains available; update Actions to
  `checkout@v7` and `setup-python@v7`.

## 0.4.0

- Add `PPOEngine`: linear critic, GAE advantages, minibatch updates and JSON checkpoints.
- Add optional Gymnasium adapter and `gym` extra (`pip install -e ".[gym]"`).
- Add `nexus train` CLI command with `--env toy|gym:<id>` and `--out` checkpoint.
- Keep lightweight `PPO` for zero-dependency teaching and backward compatibility.
- Enrich `learn()` stats with the last `update()` metrics.

## 0.3.0

- Add `nexus` CLI: `check`, `describe`, `backends` (with `--json`).
- Add `Graph.validate()` and `Graph.describe()` for pre-flight inspection.
- Wrap node failures in `NodeExecutionError` with node name and chained cause.
- Add `PPO.update()` for online, graph-driven transition updates.
- Add end-to-end `examples/pipeline.py` wiring VLA policy, environment and PPO.
- Add MIT license, CI matrix (Python 3.9–3.13), contributing guide.
- Remove placeholder `examples/hello.py`.

## 0.2.1

- Add backend status catalogue (`nexus.backends`) and consistency tests.
- Align README positioning with implementation status.

## 0.2.0

- Implement VLA adapter registry with discoverable slots.
- Merge runnable Graph Runtime, Trainer and PPO into the integrated package.

## 0.1.0

- First runnable code: `Graph.run()`, `Trainer.fit()`, `PPO.learn()`.
