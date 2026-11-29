# Integrated Architecture

NexusAI 由四层组成，所有层都用同一套图运行时串起来：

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
* **VLA** — `VLARegistry` 用工厂注册后端。`lingbot-vla`、`openvla`、`pi0`、`gr00t` 作为插槽存在：名字可发现，可 `load()`，但没有真实权重时 `infer()` 明确抛错。注册自定义工厂后，模型可以作为 `FunctionNode` 接进图。

## 设计约束

1. 零第三方依赖，保证任何 GitHub 用户克隆后可以立刻运行测试和示例。
2. 不把占位接口伪装成完整实现——插槽、未实现后端都要在 API 上显式表达。
3. 每个公开能力都有可执行测试；`python -m unittest discover -s tests` 是验收线。

## 已知边界

* VLA 插槽不是模型实现；需要外部权重 / 驱动。
* `GRPO`、`ClusterRuntime`、Robot 驱动仍是接口。
* PPO 是教学级实现，适合验证接口和流程，不适合生产训练。
