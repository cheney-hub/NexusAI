# Changelog

## Unreleased

- Pin CI to `ubuntu-24.04` so Python 3.9 remains available; update Actions to `checkout@v7` and `setup-python@v7`.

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
