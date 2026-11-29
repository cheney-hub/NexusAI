# Changelog

## Unreleased

- (no unreleased changes)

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
