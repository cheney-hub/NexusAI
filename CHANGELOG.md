# Changelog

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
