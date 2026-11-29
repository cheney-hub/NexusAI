# Implementation notes

This file records the external sources consulted for the `0.5.0` usability
pass and the concrete implementation decisions that followed. It is intended
to keep the repository honest about what is implemented versus what is only
an adapter slot.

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
