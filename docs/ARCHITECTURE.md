# Integrated Architecture

NexusAI is not another model. It is the runtime layer that connects VLA models, RL, agent systems, robotics platforms, distributed training and real-world deployment — **Build Once. Train Anywhere. Deploy Everywhere.**

这个定位通过四层落地：

```text
Agent / Robot / VLA adapters
            │
     Node / FunctionNode
            │
        Graph.run()
            │
     Runtime (Local / Cluster*)
```

* **Core** — `Graph` 负责拓扑排序、依赖注入和结果收集；`Node.step(inputs, ctx)` 是唯一执行契约。`validate()` 在运行前检查环、缺失输入和未实现节点；`describe()` 输出机器可读的图结构；节点失败被包装成带节点名的 `NodeExecutionError`，原异常保留为 `__cause__`。
* **Runtime** — `LocalRuntime` 同步执行；`ClusterRuntime` 目前是接口占位，不伪装成已实现。
* **Learning** — `Trainer.fit()` 提供最小 SGD 基线。`PPO` 是零依赖教学版：`learn()` 跑批量 episode，`update()` 接收外部 transition。`PPOEngine` 是实用级实现：线性 critic + GAE 优势估计、minibatch 更新、JSON checkpoint，以及可选 Gymnasium 离散动作环境适配。核心不依赖 numpy/torch。
* **VLA** — `VLARegistry` 用工厂注册后端。`lingbot-vla`、`openvla`、`pi0`、`gr00t` 作为插槽存在：名字可发现，可 `load()`，但没有真实权重时 `infer()` 明确抛错。

## End-to-end flow

`examples/pipeline.py` 展示图作为编排层的最小完整闭环：

```text
reset → policy (VLA adapter) → env_step → update (PPO.update)
```

每一步都是 `FunctionNode`；`Graph.run()` 负责拓扑执行与错误定位。这说明 “runtime layer” 不是口号，而是可运行的代码路径。

## Target backends

后端清单与状态由 `nexus/backends.py` 的 `TARGET_BACKENDS` 统一定义，避免文档与代码漂移：

| Backend | Category | Status |
| --- | --- | --- |
| LingBot-VLA | VLA | `slot` |
| OpenVLA | VLA | `slot` |
| π0 | VLA | `slot` |
| NVIDIA GR00T | VLA | `slot` |
| RLinf | Training | `planned` |
| LeRobot | Robotics | `planned` |
| IsaacLab | Simulation | `planned` |

`slot` 表示可发现、可加载的适配器插槽；`planned` 表示尚未接入。注册返回 `VLAModel` 的工厂即可把插槽升级为真实后端，并作为 `FunctionNode` 接进图。

## Operator surface

安装后提供 `nexus` CLI：

- `nexus check` — 安装自检与 smoke graph
- `nexus describe` — 输出示例图描述（JSON）
- `nexus backends [--json]` — 后端状态清单
- `nexus train --env toy|gym:<id> [--out checkpoint.json]` — 训练 `PPOEngine` 并可选保存 checkpoint

CI 在 Python 3.9–3.13 上执行单测、CLI 自检、训练 smoke test 和两个示例，保证“可运行”不是仅在作者机器上成立。

## 设计约束

1. 零强制依赖，保证任何 GitHub 用户克隆后可以立刻运行测试和示例。
2. 不把占位接口伪装成完整实现——插槽、未实现后端都要在 API 上显式表达。
3. 失败必须可诊断：节点名 + 异常链。
4. 每个公开能力都有可执行测试；`python -m unittest discover -s tests` 是验收线。

## 已知边界

* VLA 插槽不是模型实现；需要外部权重 / 驱动。
* RLinf / LeRobot / IsaacLab 尚未接入；`GRPO`、`ClusterRuntime`、Robot 驱动仍是接口。
* `PPO` 是教学级实现；`PPOEngine` 虽加入 critic/GAE/checkpoint，但仍是线性函数近似，不是深度神经网络策略。
