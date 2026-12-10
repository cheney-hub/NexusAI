# Releasing NexusAI

The distribution name on PyPI is **`nexusai-runtime`**. The import package is
still `nexus`, and the CLI is still `nexus`.

Publishing uses PyPI **Trusted Publishing** (OIDC); no long-lived API token is
stored in GitHub.

## One-time PyPI setup

Do this once, before the first upload:

1. Sign in to <https://pypi.org>.
2. Open **Account → Publishing** (or **Your projects → Publishing**).
3. Choose **Add a new pending publisher**.
4. Fill in exactly:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `nexusai-runtime` |
   | Owner | `cheney-hub` |
   | Repository name | `NexusAI` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

5. Save. The first successful workflow run claims the name and turns the
   pending publisher into a normal publisher.

In GitHub, create the matching environment:

**Repository → Settings → Environments → New environment → `pypi`**

Optionally restrict it to protected tags such as `v*`.

## Versioning

A release touches two files:

- `pyproject.toml`: `version = "X.Y.Z"`
- `nexus/__init__.py`: `__version__ = 'X.Y.Z'`

Also rename the top section of `CHANGELOG.md` from `## X.Y.Z (unreleased)` to
`## X.Y.Z`, and add a `docs/releases/vX.Y.Z.md` body for the GitHub release.

`v1.0.0` is immutable. Fixes ship as `v1.0.1`, `v1.0.2`, and so on; never move
or recreate a released tag.

## Pre-release checks

```bash
python -B -m unittest discover -s tests -q
python -B -m pytest -q
python -B -m build
python -B -m twine check dist/*
```

Inspect the wheel before uploading:

```bash
python -m zipfile -l dist/nexusai_runtime-X.Y.Z-py3-none-any.whl
```

It must contain `nexus/py.typed`. A version already uploaded to PyPI can only be
yanked, never replaced, so check the version first.

## Publish a release

1. Merge the release PR into `main`.
2. Create and push an annotated tag:

   ```bash
   git checkout main
   git pull origin main
   git tag -a vX.Y.Z -m "NexusAI vX.Y.Z"
   git push origin vX.Y.Z
   ```

3. On GitHub: **Releases → Draft a new release**, choose tag `vX.Y.Z`, paste
   `docs/releases/vX.Y.Z.md`, and click **Publish release**.
4. The `publish` workflow builds the sdist/wheel, runs `twine check`, and
   uploads to PyPI through OIDC.

## Dry run

**Actions → publish → Run workflow** with `publish` left as `false` builds and
validates the distributions without touching PyPI.

A manual run with `publish = true` uploads immediately. Prefer the release
trigger so the PyPI version always maps to a GitHub release and tag.

## After the first publish

Update `README.md` and `README.zh-CN.md`:

```bash
python -m pip install nexusai-runtime
```

Add the badge:

```markdown
[![PyPI](https://img.shields.io/pypi/v/nexusai-runtime)](https://pypi.org/project/nexusai-runtime/)
```

Verify from a clean environment:

```bash
python -m venv /tmp/nexus-smoke
/tmp/nexus-smoke/bin/python -m pip install nexusai-runtime
/tmp/nexus-smoke/bin/python -m nexus.cli check
```

On Windows, use `.venv\Scripts\python.exe` instead of the `/tmp` path.

## Troubleshooting

- **`invalid-publisher` / `trusted publishing` error:** the owner, repository,
  workflow filename or environment does not match the PyPI publisher exactly.
- **`File already exists`:** that version is already on PyPI. Bump the version;
  do not retry the same upload.
- **`403` from PyPI:** the workflow is missing `id-token: write`, or the GitHub
  environment is not `pypi`.
- **Import still shows an old version:** reinstall the editable package with
  `python -m pip install -e .` so `importlib.metadata` sees the new distribution
  name.
