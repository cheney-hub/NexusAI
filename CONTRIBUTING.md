# Contributing

Thanks for helping NexusAI become a usable runtime rather than another proposal.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
```

## Ground rules

1. **No fake support.** A backend is either `slot` (discoverable, `infer()` reports it is unimplemented), `planned`, or genuinely implemented. Never claim otherwise.
2. **Zero mandatory dependencies.** Core must run on plain Python 3.9+. Heavy integrations belong in optional extras or adapter factories.
3. **Every behaviour has a test.** Add a test under `tests/` for each public change.
4. **Failures must be diagnosable.** Node errors are wrapped with the node name; keep `__cause__` intact.

## Before opening a PR

```bash
python -m unittest discover -s tests
python -m nexus.cli check
python examples/quickstart.py
python examples/pipeline.py
```

Keep commits focused, e.g. `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`.
