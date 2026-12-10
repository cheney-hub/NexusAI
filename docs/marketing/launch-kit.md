# NexusAI launch kit

Practical checklist for the first public push. Everything here is copy-paste
ready; nothing requires paid promotion.

## Current state (2026-12-10)

Done:

- [x] Description, homepage and GitHub topics
- [x] `v1.0.0` release published
- [x] Social preview uploaded
- [x] Repository pinned to the profile
- [x] README, Chinese README and launch docs merged to `main`

Open:

- [ ] First PyPI publish as `nexusai-runtime`
- [ ] Public launch posts (Show HN, Reddit, X, Chinese channels)

Fix the settings first, then publish content. Sending traffic to an unconfigured
repository wastes the visit.

---

## 1. GitHub settings (15 minutes)

### Description

Replace the current description with:

> Stdlib-only execution layer for agents, robotics, VLA and WAM adapters.
> Instr + Plan + Job → one graph runtime. Python 3.9+, MIT.

### Topics

Add all of these (GitHub allows up to 20):

```text
robotics
embodied-ai
vision-language-action
vla
world-model
robot-learning
reinforcement-learning
llm-agents
agent-framework
graph-runtime
ppo
grpo
imitation-learning
diffusion-policy
python
edge-ai
```

### Homepage

Use the README until a docs site exists:

```text
https://github.com/cheney-hub/NexusAI#readme
```

### Social preview

Upload `docs/assets/social-preview.png` in
**Settings → General → Social preview**.

### Pin the repository

Pin NexusAI to the top of `https://github.com/cheney-hub`.

### First release

Create a release for the existing tag:

- Tag: `v1.0.0`
- Title: `NexusAI v1.0.0 — one execution layer for agents, robots, VLA and WAM`
- Body: paste `docs/releases/v1.0.0.md`
- Do **not** move or recreate the tag; select the existing one.

---

## 2. PyPI (important for discovery)

`nexusai` on PyPI is an unrelated project, so the distribution name is
**`nexusai-runtime`**. The import package stays `nexus`, and the CLI stays
`nexus`.

```bash
python -m pip install nexusai-runtime
```

The repository is already configured for this:

- `pyproject.toml`: `name = "nexusai-runtime"`, `version = "1.0.1"`
- `.github/workflows/publish.yml`: builds, validates and uploads through PyPI
  Trusted Publishing
- `docs/RELEASING.md`: one-time PyPI publisher setup and the release checklist

Before the first upload, configure the pending publisher on PyPI exactly as
described in `docs/RELEASING.md`. A PyPI release is permanent; a typo cannot be
deleted, only yanked.

After publishing, add to the README:

```markdown
[![PyPI](https://img.shields.io/pypi/v/nexusai-runtime)](https://pypi.org/project/nexusai-runtime/)
```

and replace the source-install block with:

```bash
python -m pip install nexusai-runtime
```

---

## 3. Show HN

Post Tuesday–Thursday, 08:00–10:00 US Eastern. Reply to every comment for the
first few hours.

**Title** (under 80 characters):

```text
Show HN: NexusAI – a stdlib-only execution layer for agents and robots
```

**Body:**

```text
Hi HN,

I built NexusAI because the same problem kept repeating in robotics and agent
projects: every model integration, training loop and deployment script grows its
own task abstraction, its own retry logic and its own checkpoint format.

NexusAI is a small runtime that collapses that into one model:

  Instr  typed callable leaf
  Plan   steps + Bind edges (sequence / parallel)
  Job    compile + run + retry + checkpoint + resume
  Graph  one runtime (local, thread pool, or injected)

It is stdlib-only, Python 3.9+, MIT, and has no mandatory dependencies. VLA and
WAM backends are explicit adapter slots: openvla, pi0, gr00t, cosmos3 and
friends are discoverable names, but they do not ship weights. Backends are
marked `slot` or `planned`, and the tests enforce that docs do not overclaim.

What is actually implemented today: typed contracts, capability negotiation,
sequence/parallel plans, all/any/quorum joins, retries, JSON checkpoints and
resume, a pure-Python PPO/GRPO engine, chunked real-time policies, and HTTP VLA
adapters.

What is not: distributed training, multi-node scheduling, robot drivers, model
weights, RACE/saga-style transactions.

Repo: https://github.com/cheney-hub/NexusAI
Quick start: python examples/quickstart.py

I would especially value feedback from people who have built robot or agent
pipelines: is the Instr/Plan/Job split the right boundary, or does it collapse
under real latency and failure modes?
```

**Rules:** one Show HN per project. Do not ask for upvotes. If it does not gain
traction, do not repost the same text; wait several weeks and publish a
different angle (for example, a deep dive on resume semantics).

---

## 4. Reddit

### r/robotics

**Title:**

```text
NexusAI: a stdlib-only execution layer for VLA/WAM adapters and robot policies
```

**Body:**

```text
I have been working on the plumbing between VLA models, policy training and
deployment, and kept rewriting the same pieces: task graphs, retries, checkpoint
resume, capability checks.

NexusAI is my attempt to make that a small reusable runtime instead of copy-paste:

- Instr: typed callable leaf
- Plan: sequence/parallel graph with explicit Bind edges
- Job: run, retry, checkpoint, resume, nested sessions
- Graph runtime: local or thread pool, injectable

Core is stdlib-only, Python 3.9+, MIT. VLA/WAM backends are adapter slots, not
bundled weights. OpenVLA, pi0, GR00T, Cosmos3 etc. are catalogued names with
`slot` status; planned backends are explicitly marked and cannot negotiate as
available.

Working today: contracts and capability negotiation, parallel joins,
checkpoints/resume, pure-Python PPO/GRPO, chunked real-time policies, HTTP VLA
adapters.

Not working / out of scope: robot drivers, weights, distributed training,
multi-node scheduling.

Repo: https://github.com/cheney-hub/NexusAI

Happy to answer questions, and equally happy to hear why this boundary is wrong
for your stack.
```

### r/reinforcementlearning

Emphasize the learning engine and the graph integration, not the robotics
marketing. Title:

```text
A stdlib-only PPO/GRPO engine inside a small typed execution graph
```

### r/MachineLearning

Read the current self-promotion rules before posting; many weeks only allow
project links in the designated thread. If a standalone post is allowed, use a
technical angle: "Checkpoint/resume semantics for multi-step agent jobs".

### r/LocalLLaMA

Only post if you can frame it around local, dependency-free agent orchestration
and the HTTP VLA adapter. Do not pretend it runs local LLMs.

---

## 5. X / Twitter thread

```text
1/ Most agent and robotics stacks do not fail because the model is weak.
They fail in the plumbing: task graphs, retries, checkpoints, resume,
capability checks.

I built NexusAI to make that plumbing small and explicit.

2/ One model:

Instr  typed callable
Plan   steps + Bind edges
Job    run + retry + checkpoint + resume
Graph  local / thread pool / injected

That is the whole semantic layer.

3/ VLA and WAM backends are adapter slots, not marketing claims.

openvla, pi0, gr00t, cosmos3 are discoverable names.
Status is `slot` or `planned`, and tests enforce the docs.

No bundled weights. No fake support.

4/ Core is stdlib-only, Python 3.9–3.13, MIT.
Zero mandatory dependencies.

PPO/GRPO, chunked real-time policies and HTTP VLA adapters are included;
PyTorch, Gymnasium and robot drivers stay optional.

5/ 30-second demo, no GPU:

git clone https://github.com/cheney-hub/NexusAI
cd NexusAI
pip install -e .
python examples/quickstart.py

6/ Repo: https://github.com/cheney-hub/NexusAI

If you build robot or agent pipelines, I would value feedback on the
Instr/Plan/Job boundary. Stars help other developers find it.
```

Attach `docs/assets/social-preview.png` or a short screen recording.

---

## 6. 中文渠道

### 知乎 / 掘金 标题候选

- 《我为什么把五个 Agent 抽象砍成一个：Instr + Plan + Job》
- 《VLA 适配器不应该假装支持：slot 与 planned 的工程价值》
- 《零依赖的 Agent 执行层：NexusAI v1.0 设计复盘》

### 文章结构

1. 问题：机器人/Agent 项目里重复出现的任务图、重试、checkpoint
2. 旧设计：Action / Behavior / Instruction / Task / Goal 的重叠
3. 新模型：Instr + Plan + Job + Graph
4. 三个关键取舍：stdlib-only、slot/planned、非分布式事务
5. 代码 demo 与真实输出
6. 已知边界与下一步
7. 仓库链接（结尾一次即可）

### V2EX

发在 `分享创造` 节点，标题：

```text
[分享创造] NexusAI：零依赖的 Agent / 机器人执行层
```

正文控制在一屏内，重点放 demo 输出和“不做什么”。

### B 站 / YouTube

5 分钟屏录：

1. `nexus check`
2. `examples/quickstart.py`
3. `examples/plan_task.py` 展示 resume
4. 切换 VLA adapter slot
5. 说明 slot / planned 的边界

---

## 7. Awesome lists

Open one PR per list, follow each list's format, and add a single line:

```markdown
- [NexusAI](https://github.com/cheney-hub/NexusAI) – Stdlib-only execution layer for agents, robotics, VLA and WAM adapters.
```

Candidate lists:

- `awesome-robotics`
- `awesome-vla` / `awesome-vision-language-action`
- `awesome-llm-agents`
- `awesome-reinforcement-learning`
- `awesome-embodied-ai`

Do not open drive-by PRs to lists that require prior contribution; read the
contributing guide first.

---

## 8. Four-week cadence

| Week | Action |
| --- | --- |
| 1 | GitHub settings, release page, social preview, PyPI publisher setup and first publish |
| 2 | Show HN + r/robotics + X thread; reply to everything |
| 3 | Publish one technical post (resume semantics or slot/planned) |
| 4 | Chinese long-form + awesome-list PRs; ship a small patch release |

Measure what matters: referrers in GitHub Insights, clone counts, PyPI downloads,
and issue quality. Stars are a lagging indicator.

---

## 9. Guardrails

- Never buy stars, use bots, or trade follows. It violates GitHub's terms and
  the audience you want will notice.
- Do not ask for upvotes on HN/Reddit.
- Do not describe `planned` backends as supported, and do not imply bundled
  weights.
- Do not post the same link to many unrelated communities in one day.
- Keep the README honest; the slot/planned table is a credibility asset, not a
  weakness.
