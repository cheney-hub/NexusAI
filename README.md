# NexusAI

Unified Infrastructure for Agent, Robotics and VLA.

NexusAI is not another model.

NexusAI is the runtime layer that connects:

- Vision-Language-Action Models
- Reinforcement Learning
- Agent Systems
- Robotics Platforms
- Distributed Training
- Real-world Deployment

**Build Once. Train Anywhere. Deploy Everywhere.**

> 当前版本 `0.4.0` 是**可运行的内核**：Graph Runtime + 实用级 PPOEngine 已经落地，但 VLA 后端仍是适配器插槽。上面是目标定位；下面的状态表说明每个后端名字落地到什么程度。`slot` = 可发现、可加载的适配器插槽（未注册真实工厂时 `infer()` 会明确报错）；`planned` = 尚未接入。不要把这张表读成“七个后端全部可用”。

文档：[RFC-0001](docs/rfc/RFC-0001-Architecture.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)。零强制依赖，Python 3.9+，MIT 许可证。

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
# 可选：Gymnasium 环境支持
python -m pip install -e ".[gym]"
```

从仓库根目录也可以直接跑示例（示例会自行处理 `sys.path`）。

## CLI

安装后获得 `nexus` 命令：

```bash
nexus check                 # 安装自检：验证图并跑一个 smoke graph
nexus describe              # 打印示例图的结构（JSON）
nexus backends              # 列出后端状态
nexus backends --json       # JSON 输出，便于脚本消费
nexus train --env toy --episodes 200 --steps 1 --out policy.json
nexus train --env gym:CartPole-v1 --episodes 200 --steps 200
```

CI 里对应的是 `python -m nexus.cli check` 和一个短 `train` smoke test。

## Backend status

来源：`nexus.backends.TARGET_BACKENDS`，测试 `tests/test_backends.py` 保证文档与代码一致。

| Backend | 类别 | 状态 | 入口 |
| --- | --- | --- | --- |
| LingBot-VLA | VLA | `slot` | `VLARegistry.load("lingbot-vla")` |
| OpenVLA | VLA | `slot` | `VLARegistry.load("openvla")` |
| π0 | VLA | `slot` | `VLARegistry.load("pi0")` |
| NVIDIA GR00T | VLA | `slot` | `VLARegistry.load("gr00t")` |
| RLinf | Training | `planned` | 待接入 |
| LeRobot | Robotics | `planned` | 待接入 |
| IsaacLab | Simulation | `planned` | 待接入 |

## 能跑的接口

### `graph.run()` — 拓扑执行

```python
from nexus import Graph, FunctionNode

graph = Graph("arithmetic")
graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
graph.add_node(FunctionNode(lambda inc: inc * 10, name="scale"))
graph.connect("x", "inc", key="x")
graph.connect("inc", "scale", key="inc")

print(graph.run({"x": 2}))              # {'inc': 3, 'scale': 30}
print(graph.describe()["order"])        # ['inc', 'scale']
```

支持 `graph.validate(inputs)` 预检（环、缺失输入、未实现节点）、共享 `ctx`、自定义 runtime。

### `trainer.fit()` — 最小 SGD 训练器

```python
from nexus import Trainer

trainer = Trainer(lr=0.05, epochs=300)
result = trainer.fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])
print(result["history"][0], "->", result["history"][-1])
print(trainer.predict([5]))
```

### `PPOEngine` — 实用级策略梯度

`PPO` 保留为零依赖教学版；`PPOEngine` 增加线性 critic、GAE、minibatch 和 JSON checkpoint，接口兼容。

```python
from nexus import PPOEngine

engine = PPOEngine(
    n_actions=3, lr=0.1, gamma=0.99, lam=0.95,
    epochs=4, minibatch_size=32, seed=7,
)
stats = engine.learn(env, episodes=200, max_steps=1)  # env: reset()/step()

# 图自己收集 transition（含 next_state / done）时：
engine.update([{
    "state": [1.0], "action": 2, "reward": 1.0,
    "next_state": [0.0], "done": True,
}])

engine.save("policy.json")          # checkpoint
engine = PPOEngine.load("policy.json")
```

`stats` 包含 `updates`、`baseline`、`mean_return`、`mean_advantage`。Gymnasium 离散动作环境可用 `--env gym:<id>` 或 `GymEnvAdapter` 直接接入（需安装 `.[gym]`）。

### `VLARegistry` — VLA 后端适配器

```python
from nexus import FunctionVLAModel, Graph, FunctionNode, VLARegistry

vla = VLARegistry()
vla.list()   # ['gr00t', 'lingbot-vla', 'openvla', 'pi0']

@vla.register("toy-vla")
def make_model(offset):
    return FunctionVLAModel(lambda x: x + offset, name="toy-vla")

vla.load("toy-vla", offset=2).infer(3)   # 5
```

## 端到端管线

`examples/pipeline.py` 用一个图串起 reset → VLA policy → env step → PPO update：

```bash
python examples/pipeline.py
# pipeline order: ['reset', 'policy', 'env_step', 'update']
# greedy accuracy after 120 graph-driven steps: 67%
```

这才是 NexusAI 的核心用法：图不是孤立 demo，而是训练/推理循环的编排层。

## 失败诊断

节点抛错会包装成 `NodeExecutionError`，消息里带节点名，原异常保留在 `__cause__`：

```python
from nexus import Graph, FunctionNode, NodeExecutionError

graph = Graph("bad")
graph.add_node(FunctionNode(lambda: 1 / 0, name="explode"))
try:
    graph.run()
except NodeExecutionError as exc:
    print(exc)              # node 'explode' failed: division by zero
    print(type(exc.__cause__).__name__)  # ZeroDivisionError
```

## 验证

```bash
python -m unittest discover -s tests
python examples/quickstart.py
python examples/pipeline.py
nexus check
nexus train --env toy --episodes 5 --steps 1
```

GitHub Actions 在 Python 3.9–3.13 上自动跑同一套命令。

## 路线图

- [x] Graph Runtime（拓扑执行、校验、诊断、runtime 接口）
- [x] `trainer.fit()` / `PPO.learn()` / `PPO.update()` 可运行
- [x] `PPOEngine`：critic、GAE、minibatch、checkpoint、Gymnasium 适配
- [x] VLA 注册表、插槽机制、后端状态目录
- [x] CLI、CI、MIT 许可证、贡献指南、端到端管线
- [ ] 用真实 VLA 后端替换插槽（需要模型权重 / 驱动）
- [ ] 接入 RLinf / LeRobot / IsaacLab
- [ ] `ClusterRuntime` 真实并行执行（对应 Build Once / Train Anywhere）
- [ ] `GRPO` 实现
- [ ] Agent / Robot 与图运行时的深度集成（对应 Deploy Everywhere）

## License

MIT — 见 [LICENSE](LICENSE)。
