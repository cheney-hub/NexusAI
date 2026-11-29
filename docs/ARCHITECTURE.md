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

* **Core** — `Graph` 负责拓扑排序、依赖注入和结果收集；`Node.step(inputs, ctx)` 是唯一执行契约。
* **Runtime** — `LocalRuntime` 同步执行；`ClusterRuntime` 目前是接口占位，不伪装成已实现。
* **Learning** — `Trainer.fit()` 提供最小 SGD 基线；`PPO.learn()` 提供离散动作的 clipped surrogate 更新。两者都不依赖 numpy/torch。
* **VLA** — `VLARegistry` 用工厂注册后端。`lingbot-vla`、`openvla`、`pi0`、`gr00t` 作为插槽存在：名字可发现，可 `load()`，但没有真实权重时 `infer()` 明确抛错。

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

## 设计约束

1. 零第三方依赖，保证任何 GitHub 用户克隆后可以立刻运行测试和示例。
2. 不把占位接口伪装成完整实现——插槽、未实现后端都要在 API 上显式表达。
3. 每个公开能力都有可执行测试；`python -m unittest discover -s tests` 是验收线。

## 已知边界

* VLA 插槽不是模型实现；需要外部权重 / 驱动。
* RLinf / LeRobot / IsaacLab 尚未接入；`GRPO`、`ClusterRuntime`、Robot 驱动仍是接口。
* PPO 是教学级实现，适合验证接口和流程，不适合生产训练。
