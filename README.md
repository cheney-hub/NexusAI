# NexusAI

**Unified infrastructure for agents, robotics and VLA — with a runnable core.**

原 RFC 见 [RFC-0001](docs/rfc/RFC-0001-Architecture.md)，整合后的架构说明见 [ARCHITECTURE.md](docs/ARCHITECTURE.md)。

当前版本 `0.2.0`：在可运行的 Graph Runtime 之上加入 VLA（Vision-Language-Action）适配器注册表。零第三方依赖，Python 3.9+。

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

`lingbot-vla` / `openvla` / `pi0` / `gr00t` 目前是**适配器插槽**：可发现、可 `load()`，但没有真实权重；调用 `infer()` 会明确报错。要接入真实后端，只需注册返回 `VLAModel` 的工厂，它就能作为节点接进 `Graph`。

## 目录

| 路径 | 内容 |
| --- | --- |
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
- [x] VLA 注册表与插槽机制
- [ ] 用真实 VLA 后端替换插槽（需要模型权重 / 驱动）
- [ ] `ClusterRuntime` 真实并行执行
- [ ] `GRPO` 实现
- [ ] Agent / Robot 与图运行时的深度集成

这是内核而非完整框架：先保证每个 API 可以运行、可以测试，再接入重依赖后端。
