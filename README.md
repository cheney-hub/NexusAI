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

> 当前版本 `0.2.1` 是**可运行的内核**，不是完整框架。上面是目标定位；下面的状态表说明每个后端名字落地到什么程度。`slot` = 可发现、可加载的适配器插槽（未注册真实工厂时 `infer()` 会明确报错）；`planned` = 尚未接入。不要把这张表读成“七个后端全部可用”。

原 RFC 见 [RFC-0001](docs/rfc/RFC-0001-Architecture.md)，整合架构见 [ARCHITECTURE.md](docs/ARCHITECTURE.md)。零第三方依赖，Python 3.9+。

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

## 先跑起来

```bash
python examples/quickstart.py
python -m unittest discover -s tests
```

不需要 `pip install`；示例会把仓库根目录加入 `sys.path`。

## 四个能跑的接口

### 1. `graph.run()` — 拓扑执行

```python
from nexus import Graph, FunctionNode

graph = Graph("arithmetic")
graph.add_node(FunctionNode(lambda x: x + 1, name="inc"))
graph.add_node(FunctionNode(lambda inc: inc * 10, name="scale"))
graph.connect("x", "inc", key="x")      # "x" 是外部输入
graph.connect("inc", "scale", key="inc")

print(graph.run({"x": 2}))              # {'inc': 3, 'scale': 30}
```

支持环检测、缺失输入校验、共享 `ctx` 和自定义 runtime（实现 `execute(node, inputs, ctx)`）。

### 2. `trainer.fit()` — 最小 SGD 训练器

```python
from nexus import Trainer

trainer = Trainer(lr=0.05, epochs=300)
result = trainer.fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])
print(result["history"][0], "->", result["history"][-1])
print(trainer.predict([5]))
```

### 3. `ppo.learn()` — clipped surrogate 策略梯度

```python
from nexus import PPO

ppo = PPO(n_actions=3, lr=0.2, epochs=4, seed=7)
stats = ppo.learn(env, episodes=200, max_steps=1)  # env: reset()/step()
action = ppo.act([1.0], greedy=True)
```

### 4. `VLARegistry` — VLA 后端适配器

```python
from nexus import FunctionVLAModel, Graph, FunctionNode, VLARegistry

vla = VLARegistry()
vla.list()   # ['gr00t', 'lingbot-vla', 'openvla', 'pi0']

@vla.register("toy-vla")
def make_model(offset):
    return FunctionVLAModel(lambda x: x + offset, name="toy-vla")

vla.load("toy-vla", offset=2).infer(3)   # 5
```

注册返回 `VLAModel` 的工厂后，该后端就能作为 `FunctionNode` 接进 `Graph`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `nexus/backends.py` | 目标后端目录与状态 |
| `nexus/core/graph.py` | 图构建、拓扑排序、执行 |
| `nexus/core/node.py` | `Node` / `FunctionNode` |
| `nexus/runtime/local.py` | 进程内执行后端 |
| `nexus/learning/trainer.py` | SGD 线性模型 |
| `nexus/learning/ppo.py` | 离散动作 PPO |
| `nexus/vla/registry.py` | VLA 适配器注册表 |
| `nexus/agents/base.py` | Agent 接口 |
| `nexus/robotics/base.py` | Robot 接口 |
| `tests/` | 可执行单元测试 |
| `examples/quickstart.py` | 四个接口的完整演示 |

## 路线图

- [x] Graph Runtime（拓扑执行、runtime 接口、测试）
- [x] `trainer.fit()` / `ppo.learn()` 可运行
- [x] VLA 注册表、插槽机制与后端状态目录
- [ ] 用真实 VLA 后端替换插槽（需要模型权重 / 驱动）
- [ ] 接入 RLinf / LeRobot / IsaacLab
- [ ] `ClusterRuntime` 真实并行执行（对应 Build Once / Train Anywhere）
- [ ] `GRPO` 实现
- [ ] Agent / Robot 与图运行时的深度集成（对应 Deploy Everywhere）
