# Contributing to NexusAI

Thanks for taking a look. NexusAI is intentionally small: the fastest way to
get a change merged is to keep it small too.

## Ground rules

- **Core stays stdlib-only.** `dependencies = []` is a feature. Optional
  integrations belong behind extras such as `[gym]`.
- **Python 3.9+.** CI runs 3.9 through 3.13. Avoid newer syntax and runtime APIs.
- **No history rewrites.** Released tags are immutable; fixes land as new commits.
- **Be honest about backends.** A backend is `slot` (discoverable, needs a
  registered factory) or `planned` (no adapter yet). Do not describe either as
  bundled or production-ready.
- **Every behaviour has a test.** Add a test under `tests/` for each public
  change.
- **Failures must be diagnosable.** Node errors are wrapped with the node name;
  keep `__cause__` intact.
- **No distributed-transaction semantics.** Retries, checkpoints and resume are
  in scope. RACE, saga compensation and exactly-once delivery are not.

## Development setup

```bash
git clone https://github.com/cheney-hub/NexusAI.git
cd NexusAI
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[gym,dev]"
```

## Before opening a pull request

```bash
python -m unittest discover -s tests -v
python -B -m pytest -q
python -m nexus.cli check
python examples/quickstart.py
python examples/pipeline.py
python examples/plan_task.py
python examples/goal_dag.py
```

A change that fixes behavior should include a regression test. New public
behavior should be reflected in `README.md` and `CHANGELOG.md`.

## Style

- Match the surrounding code; prefer explicit names over clever abstractions.
- Keep public surface area small. Add a compatibility shim only when an existing
  released name must keep working.
- Type hints are welcome but must not require `typing_extensions`.
- No formatter is enforced; keep diffs focused and avoid drive-by rewrites.

## Pull requests

1. Branch from `main` (or from an active review branch when asked).
2. Describe the problem, the fix, and the verification you ran.
3. Keep one logical change per PR when practical.
4. Do not bump the version or move tags in a feature PR.

## Reporting issues

Include your Python version, OS, the command you ran, and the full traceback.
If the issue involves a VLA/WAM backend, say whether it is a `slot` with a
registered factory or a `planned` backend.

## License

By contributing you agree that your contribution is licensed under the MIT
License, the same as the project.
