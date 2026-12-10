# NexusAI v1.0.0 全球/外部评审综合报告

评审对象：`v1.0.0`（annotated tag `f12e802548a1f2f5ebb500522dcdb65c7335f5fc`，commit `e591efb57a08ec08db6bf98ef9c5725630bfccab`）。

## 1. 评审方式

用户澄清“AI”指具备推理能力的外部模型（如 DeepSeek），且评审资料应从公开 GitHub 仓库获取，而不是由本地代理闭门评审。据此采用三层路径：

1. **公开 GitHub 资料**：`https://github.com/cheney-hub/NexusAI`。仓库公开，外部 AI 无需密钥或登录即可读取 `README.md`、`CHANGELOG.md`、`pyproject.toml`、`docs/`、源码与 tag。已核验 API 返回的 tag object 与本地一致。可直接粘贴的评审请求见 `docs/EXTERNAL_REVIEW_REQUEST.md`，它只引用公开 GitHub 链接。
2. **四份本地只读推理评审**：语义/API 层、发布/文档层、基础设施层、学习/WAM/VLA 层。全部只读、未改动文件。
3. **外部权威资料核验**：PEP 562 模块级 `__getattr__`/`__dir__`；Python packaging 的插件发现约定；A2A 横向 agent 互联与 MCP 纵向工具连接；WAM survey 的 action alignment / factorization / 长时程记忆挑战；VLA 实时推理的端/边/云延迟问题；PPO 的 GAE、bootstrap、minibatch、clipping、advantage normalization 实现细节。

评审硬约束：不改写历史、不 force-push、Core stdlib-only、CI 保持 3.9–3.13 + extras、VLA/WAM 状态语言准确（`slot` / `planned`）、不做 RACE/saga/分布式事务/取消语义、保持完成定义（LOC ≤ 5,200、`__all__` ≤ 25、`import nexus` 加载 ≤ 10 子模块、测试全绿、无重复权威）。

## 2. 共识闪光点

- **语义收敛真实落地**：`Instr` + `Plan` + `Job` 单一链路；旧名是 lazy shim，不是第二套实现。
- **单一权威有代码支撑**：单一 `Registry`、单一 capability 目录、单一 checkpoint envelope、单一 `Policy` 引擎、单一 `ChunkPolicy` 状态机。
- **零依赖与诚实边界**：core 无强制依赖；`slot` 可发现但无内置权重，`planned` 无适配器；`tests/test_backends.py` 锁住文档与代码目录一致。
- **PEP 562 懒门面**：canonical `__all__` 正好 25，`import nexus` 不加载任何子模块，132 个旧名可解析。
- **工程化基础**：原子 checkpoint（临时文件 + fsync + replace）、Gymnasium 5 值 step 与 terminated/truncated 分离、CI 固定 `ubuntu-24.04` 保证 3.9 可用。

## 3. 已接受并实施的低风险优化（post-tag commit）

| 问题 | 来源 | 处理 |
| --- | --- | --- |
| `import nexus.runtime.base` 循环导入失败 | 基础设施层 | `nexus/core/graph.py` 把 `LocalRuntime` 改为 `Graph.run()` 内局部导入；独立进程冒烟测试覆盖 |
| `WAM._accepts()` 把 `lambda obs, **kw` 用 `observation=` 调用导致 README 示例崩溃 | 发布/文档层、学习层 | 收窄 keyword 判定；仅 `observation` 键避开异名位置参数，其余 kwargs 仍可透传 |
| 能力声明中裸字符串被逐字符拆分；`RuntimeCapabilities` dataclass 不可迭代导致协商崩溃 | 基础设施层（两份报告共识） | `nexus/capabilities.py` 统一 `_coerce_capabilities()`；backend 字符串按目录名解析 |
| `migrate()` 是死路径；序列化失败泄漏 `TypeError` | 基础设施层 | `JsonCheckpointStore.load()` 接入 `migrate()`；`save()` 捕获 `(OSError, TypeError, ValueError)` 并包装为 `CheckpointError` |
| `ChunkPolicy`：失败 prefetch 永久锁死、sync 异常绕过 fallback、prefetch 丢失 kwargs、`observe()` 对 `step()` 无效 | 学习层（两份报告共识） | 失败 future `discard()`；`_sync_chunk()` 包装 `InferenceError`；kwargs 透传；`step()` 以 `_last_observation` 为默认值 |
| 学习层 checkpoint：GRPO+MLP 丢权重、PPO 加载后 `_use_critic` 翻转、`Policy.load()` 拒绝 `nexus-ppo-v1` | 学习层（两份报告共识） | 保存显式 `use_critic` 与原始 `value_lr` 哨兵；所有模式保存 MLP；`Policy.load()` 接受 PPO 格式 |
| CLI `--policy linear` 实际为 MLP；GRPO 忽略 `--hidden` | 语义/API 层、发布层 | linear 保持 linear 且忽略 `--hidden`；mlp 默认 `(32,)`；GRPO 也透传 `hidden_sizes` |
| 注册到目录名下的具体 adapter 仍继承目录能力，空 adapter 被误报支持 `rtc` | 基础设施层 | `Registry.load()` 只对内置 slot 合并目录能力；已注册 adapter 以其自身声明为准 |
| `Job.run()` 即时 outputs 被 `_json_safe` 提前扁平化，tuple/自定义对象在成功路径就丢类型 | 语义/API 层 | 运行期 `progress` 保存原值；仅在写 checkpoint 时扁平化 |
| 多子 Job 失败 checkpoint 丢失部分 outputs | 语义/API 层 | `_write_checkpoint()` 在 `results` 为空时回退到 `result.outputs` |
| `__version__` 字符串比较错误（`1.0.10 < 1.0.2`、pre-release 覆盖稳定版） | 发布层、基础设施层 | 改为数值 release tuple 比较 |
| `CHANGELOG.md` 仍写 `1.0.0 (unreleased)` | 发布层 | 标记 1.0.0 已发布，新增 `1.0.1 (unreleased)` 记录 post-tag 修复 |

新增 `tests/test_v101_fixes.py`：19 个回归测试覆盖以上行为。

## 4. 明确延后（不进入本轮）

| 建议 | 延后原因 |
| --- | --- |
| 递归化 effect 安全检查、把 CUSTOM predicate 纳入 digest、显式 join 标记 | 会拒绝此前可提升的 Job 或使既有 checkpoint digest 失效，属语义/兼容变更 |
| 重构 capability 权威（目录声明 vs adapter 实例声明优先级） | 已在 `Registry.load()` 区分内置 slot 与已注册 adapter；更完整的“构造后动态能力”契约仍需独立设计 |
| 插件重名策略、`WAMProgram.register()` 保留名保护、`RuntimeRegistry` 默认能力收紧 | 改变现有注册行为，需弃用周期 |
| 加锁的并发 resume 快照、`ClusterRuntime` 真正取消、saga/补偿编排 | 与“无取消语义/无分布式事务”硬约束冲突 |
| checkpoint checksum、路径 root 收敛、统一 `checkpoint_version` | 涉及 legacy int 版本与 Windows 平台差异，需独立设计与回归 |
| PPO old log-prob 记录、KL 梯度修正、WAM 权重 checkpoint、HTTP 超时可配置 | 改变训练数值语义或引入新 API，不适合补丁级优化 |
| CI tag 触发/PyPI 发布、sdist 纳入 docs/examples、`py.typed` | 属发布工程增强，可在下一独立提交处理 |

## 5. 验证结果

- `python -B -m unittest discover -s tests -q`：**99 tests OK，1 skipped**（8 个 v0.7 兼容测试 + 19 个新增回归测试）。
- `python -B -m pytest -q`：**98 passed, 1 skipped, 4 subtests passed**。
- Python 3.9 grammar：`ast.parse(..., feature_version=(3,9))` 全部 101 个 Python 文件（含 tests/examples）通过。
- 完成定义：`nexus/` 46 files / 4,271 physical lines；`__all__ = 25`；`import nexus` 后 `sys.modules` 中 `nexus.*` 子模块为 0。
- 示例：quickstart / plan_task / goal_dag / wam_composed / grpo_bandit / gym_ppo 均通过。
- CLI：`check`、`check --json`、`train --env toy` 均通过。
- Git：`v1.0.0` 保持在 `e591efb`，本轮改动位于新分支 `review/1.0.1-optimizations`，未改写历史、未打新 tag。

## 6. 外部评审获取方式

浏览器当前未登录 GitHub，因此无法代为安装 CodeRabbit/Greptile 或创建 PR。仓库公开，外部 AI 可直接访问：

- 仓库：`https://github.com/cheney-hub/NexusAI`
- 目标 tag：`v1.0.0`
- 原始文件：`https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/<path>`
- 文件树 API：`https://api.github.com/repos/cheney-hub/NexusAI/git/trees/v1.0.0?recursive=1`

免费路径结论：CodeRabbit 对公开仓库免费（<10 stars 可在 PR 中 `@coderabbitai review` 手动触发）；Greptile 对符合资格的 OSS 免费；Sourcery 对公共仓库免费。**GitHub Copilot Free 不包含 PR 代码审查**。这些路径通常需要用户登录后安装应用或创建 PR；本轮已先把可直接粘贴给 DeepSeek 的评审请求准备好。

## 7. 结论

v1.0 的架构收敛方向正确。本轮最高价值不是新增协议或模型，而是修复“状态恢复 + 失败恢复 + 接口语义一致性”。以上 12 类修复均为 thin patch、无新依赖、不改变已发布 tag；延后项均涉及兼容契约或硬约束，需要独立设计。

## 8. 1.0.1 follow-up fixes (post-review)

This pass re-checked the remaining external-review items against the branch and
closed the still-reproducible cases:

- WAM adapter wrappers filter keywords against the wrapped signature; progressive
  `denoise_steps`/`previous` no longer leak into observation-only callables.
- Parallel plans use failure-capturing instruction nodes, so `any`/`quorum`/custom
  joins run instead of aborting on the first raised child.
- Resume retries failed children; older checkpoints that cached a failed output as
  completed are no longer trusted.
- Explicit `Bind` edges count as incoming and survive automatic value edges; named
  single-input contracts keep their mapping when bound explicitly.
- Monte-Carlo returns stop at terminated episode boundaries.
- Non-object JSON checkpoints and migrations returning non-mappings raise
  `CheckpointError`.
- `supports()` and backend-string capability reports exclude `planned` backends.
- `infer_chunk()` filters unsupported kwargs; the HTTP VLA adapter accepts a
  per-call timeout.
- `ChunkPolicy.reset()` clears cached action/observation; `workers != 1` is
  rejected by `AsyncPrefetcher` and `RealtimePolicy`.
- Release engineering: CI runs on `v*` tags, smoke-installs the wheel, and the
  package ships `py.typed`. Stale `replace=True`/`max_queue`/fusion wording in
  `docs/IMPLEMENTATION_NOTES.md` was corrected.

Verification after this pass: `unittest` 116 tests OK / 1 skipped; `pytest`
115 passed / 1 skipped / 7 subtests passed; Python 3.9 grammar passes; CLI and
offline examples pass.
