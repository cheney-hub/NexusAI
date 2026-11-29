# Integrated Architecture

NexusAI is not another model. It is the runtime layer that connects VLA models, WAMs, RL, agent systems, robotics platforms, distributed training and real-world deployment — **Build Once. Train Anywhere. Deploy Everywhere.**

这个定位通过五层落地：

```text
Agent / Robot / VLA / WAM adapters
             │
 Semantic plan layer (Instruction / Action / Behavior / Task / Goal / promote)
             │
 Contract layer (sessions / capabilities / chunk policy / checkpoints)
             │
      Node / FunctionNode
             │
    Graph.run() / Graph.levels()
             │
 Runtime (Local / Cluster thread pool / injected external runtime)
             │
 Learning (PPO / PPOEngine / GRPO / ParallelRollout)
```

v0.7 的 contract 层是**可选叠加**：Graph 仍是唯一执行底座，但长时任务不再依赖隐式全局状态。`ComposedWAM` 按 `session` 保存 latent；`ChunkExecutionPolicy` 把“提交前缀 + 在途 chunk + 陈旧/截止时间 + 队列背压 + fallback”收成一个可观测对象；`nexus.capabilities` 与 `nexus.runtime.protocol` 为外部插件和 runtime 提供机器可读协商；`nexus.checkpoint` 提供原子、可迁移的恢复点。

v0.8 在其上增加**语义计划层**：`Instruction` 是有类型契约的叶节点，`Action` 是顺序指令链，`Behavior` 是串行/并行拓扑，`Task` 是带生命周期策略、层级 session 和 checkpoint 的可调度单元；契约闭合的 Task 可通过 `promote_task(strict=True)` 重新成为 Instruction。v0.8.1 增加 `Goal`：把多个 Task 组织成任务级 DAG，用 `all` / `any` / `quorum(k)` / 自定义谓词判定整体成败，并可提升为 Instruction。关键设计是**语义分层、执行扁平化**：这些角色全部编译为一个 `Graph`，不会引入第二套 DAG 引擎。能力需求与后端提供能力分开记录，在执行前协商；checkpoint 只在 Task / Goal 边界写入，恢复时跳过已完成节点并拒绝无守卫副作用的自动重试。单个 Task 失败被捕获为结果值，`any`/`quorum` Goal 可据此从其余任务成功。所有这些 API 都是 append-only，v0.5/v0.6/v0.7 的 `graph.run()`、`trainer.fit()`、`ppo.learn()` / `PPOEngine` 调用不变。

* **Core** — `Graph` 负责拓扑排序、依赖注入和结果收集；`Node.step(inputs, ctx)` 仍是唯一执行契约。`levels()` 把互不依赖的节点分组，供并行 runtime 使用；`validate()` 与 `describe()` 保持原有语义；节点失败包装成带节点名的 `NodeExecutionError`。
* **Runtime** — `LocalRuntime` 同步执行；`ClusterRuntime`（别名 `ThreadRuntime`）按依赖层用线程池并发执行，不需要 pickle；多机/多 GPU 后端应作为外部 runtime 注入 `graph.run(runtime=...)`。
* **Learning** — `Trainer.fit()` 是最小 SGD 基线。`PPO` 是零依赖教学版；`PPOEngine` 提供 critic、GAE、minibatch、MLP、checkpoint；`GRPO` 用组相对优势 + clipped surrogate + KL 惩罚；`ParallelRollout` / `RolloutWorker` 提供 RLinf 风格 env worker 池并输出 `PPOEngine.update()` 可直接消费的 transition。
* **VLA / WAM** — `VLARegistry` 与 `WAMRegistry` 用工厂注册后端；`nexus.plugins` 可通过 `nexus.vla` / `nexus.wam` entry point 发现外部插件。VLA 的四个名字和 WAM 的五个名字都是 `slot`：可发现、可加载，但没有真实权重/驱动时明确抛错。
* **WAM composition** — `FuturePredictor` / `ActionExpert` 是两个可替换分支，`ComposedWAM` 用 `WAMProgram` 组合出 joint、video→action、action→video、decoupled、IDM、FDM 和 fast 七种交互程序；`progressive_steps` 表达由粗到细的 refinement。没有内置视频扩散或动作大模型。

## End-to-end flow

`examples/pipeline.py` 展示图作为编排层的最小完整闭环：

```text
reset → policy (VLA adapter) → env_step → update (PPO.update)
```

`examples/wam_composed.py` 展示未来/动作分支组合与实时 chunk 执行：

```text
observation → progressive future → action expert → overlapping chunks → blended action
```

`examples/parallel_runtime.py` 展示依赖层并发和并行 rollout：

```text
[left ∥ right] → sum        actor policy → env workers → flat transitions → PPOEngine.update()
```

`examples/contract_first.py` 展示 v0.7 contract 层：

```text
session-scoped latent → capability report → chunk decision → atomic resume checkpoint
```

`examples/plan_task.py` 展示 v0.8 语义计划层：

```text
contract → instruction → action → behavior → task → checkpoint resume → promoted instruction
```

`examples/goal_dag.py` 展示 v0.8.1 Goal 层：

```text
task DAG → success policy → nested session → goal checkpoint → promoted instruction
```

每一步都是可运行代码，而不是架构图里的占位符。

## Target backends

后端清单与状态由 `nexus/backends.py` 的 `TARGET_BACKENDS` 统一定义，避免文档与代码漂移：`BackendSpec` 还带 `capabilities` 与 `programs`，可供 `supports()`、CLI 和注册表查询。

| Backend | Category | Status |
| --- | --- | --- |
| LingBot-VLA | VLA | `slot` |
| OpenVLA | VLA | `slot` |
| π0 | VLA | `slot` |
| NVIDIA GR00T | VLA | `slot` |
| OpenWAM | WAM | `slot` |
| Fast-WAM | WAM | `slot` |
| NVIDIA Cosmos 3 | WAM | `slot` |
| LaWAM | WAM | `slot` |
| Long-WAM | WAM | `slot` |
| RLinf | Training | `planned` |
| LeRobot | Robotics | `planned` |
| IsaacLab | Simulation | `planned` |

`slot` 表示可发现、可加载的适配器插槽；`planned` 表示尚未接入真实后端。注册返回 `VLAModel` / `WorldActionModel` 的工厂即可把插槽升级为真实后端。

## Operator surface

安装后提供 `nexus` CLI：

- `nexus check` — 安装自检与 smoke graph
- `nexus describe` — 输出示例图描述（JSON）
- `nexus backends [--json] [--category] [--capability]` — 后端状态与能力
- `nexus wam [--slots|--list-programs|--demo|--discover-plugins]` — WAM 接口检查
- `nexus plugins` — 发现 VLA/WAM entry point 插件
- `nexus plan [--describe]` — 编译并运行 v0.8 语义计划 smoke test
- `nexus goal [--describe]` — 编译并运行 v0.8.1 多任务 Goal smoke test
- `nexus train --env toy|gym:<id> [--out checkpoint.json]` — 训练 `PPOEngine`
- `nexus grpo --env toy|gym:<id>` — 训练 `GRPO`

CI 在 Python 3.9–3.13 上执行单测、CLI 自检、训练 smoke test 和示例，保证“可运行”不是仅在作者机器上成立。

## 设计约束

1. 零强制依赖，保证任何 GitHub 用户克隆后可以立刻运行测试和示例。
2. 不把占位接口伪装成完整实现——插槽、未实现后端都要在 API 上显式表达。
3. 失败必须可诊断：节点名 + 异常链。
4. 每个公开能力都有可执行测试；`python -m unittest discover -s tests` 是验收线。
5. 并行是加法：同步 `Graph.run()` 与 `Node.step()` 契约保持不变。

## 已知边界

* VLA / WAM 插槽不是模型实现；需要外部权重 / 驱动。
* RLinf / LeRobot / IsaacLab 尚未接入真实训练后端；Robot 驱动仍是接口。
* `ClusterRuntime` 是进程内线程池，不是多机/多 GPU 分布式执行器。
* `GRPO` 是零依赖实现，不是 FSDP / 多节点训练器。
* `PPO` 是教学级实现；`PPOEngine` 的 critic 仍是线性函数近似。
