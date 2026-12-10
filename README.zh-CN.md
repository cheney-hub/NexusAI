# NexusAI

**面向 Agent、机器人与 VLA / WAM 适配器的薄执行层。**

Build Once. Train Anywhere. Deploy Everywhere.

[English](README.md) · 简体中文

[![tests](https://github.com/cheney-hub/NexusAI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/cheney-hub/NexusAI/actions/workflows/tests.yml)
[![Python 3.9–3.13](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB)](pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/nexusai-runtime)](https://pypi.org/project/nexusai-runtime/)

NexusAI 不是另一个模型。它是模型、训练循环和真实部署之间的一层小运行时：
一个带类型的指令、一张计划图、一套 Job 生命周期、一个图执行器。

零强制依赖 · 纯标准库 · Python 3.9+ · MIT

## 30 秒运行

```bash
git clone https://github.com/cheney-hub/NexusAI.git
cd NexusAI
python -m pip install -e .
python examples/quickstart.py
```

真实输出（无需 GPU、无需下载权重、无需启动服务）：

```text
graph.run(): {'inc': 3, 'scale': 30}
trainer.fit(): mse 33.0000 -> 0.000000
  predict([5]): 11.0
ppo.learn(): greedy accuracy 33% -> 67%
vla registry: ['gr00t', 'lingbot-vla', 'openvla', 'pi0', 'toy-vla']
graph.run() with VLA policy: {'policy': 5}
```

## 为什么是 NexusAI

- **一个语义模型，而不是五个。** `Instr` + `Plan` + `Job` 取代了重叠的
  `Action` / `Behavior` / `Instruction` / `Task` / `Goal`。
- **换模型不改主循环。** VLA / WAM 后端是适配器槽位；`openvla`、`pi0`、
  `gr00t`、`cosmos3` 是可发现的名字，不是硬编码导入。
- **失败处理在执行路径里。** 重试、checkpoint、resume、并行 join 和能力协商
  都是运行时的一部分，而不是示例里的临时代码。
- **刻意保持小。** 核心只用标准库；PyTorch、NumPy、Gymnasium、机器人驱动和
  模型权重都是可选、外部的。

## 它是什么 / 不是什么

| 是 | 不是 |
| --- | --- |
| Agent / 机器人代码的薄执行层 | 又一个基础模型或权重包 |
| 带类型的 `Instr` → `Plan` → `Job` 模型 | VLA / WAM 的替代品 |
| 明确标注 `slot` / `planned` 的适配器槽位 | 对尚不存在的后端假装支持 |
| 纯 Python 的 PPO / GRPO 参考实现 | 分布式训练框架 |
| 本地 / 线程图运行时，可注入后端 | 多节点调度器或机器人驱动 |
| `Job` 边界的 checkpoint、重试和 resume | RACE、saga 或分布式事务 |

## 安装

```bash
python -m pip install nexusai-runtime
```

或者从源码安装：

```bash
git clone https://github.com/cheney-hub/NexusAI.git
cd NexusAI

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

python -m pip install -e .
# 可选：Gymnasium 环境
python -m pip install -e ".[gym]"
```

## 核心模型

```text
Instr  (带类型的可调用叶子)
  ↓
Plan   (steps + Bind 边；顺序 / 并行拓扑)
  ↓
Job    (编译 + 运行 + 重试 + checkpoint + 嵌套 session)
  ↓
Graph  (一个运行时：Local / Cluster / 注入)
```

```python
from nexus import Contract, FunctionInstr, Job, Plan, Success

contract = Contract("calc", inputs={"value": "int"}, outputs={"value": "int"})
inc = FunctionInstr(lambda value: {"value": value + 1}, contract=contract, name="inc")
double = FunctionInstr(lambda value: {"value": value * 2}, contract=contract, name="double")

plan = Plan.sequence("calc", (inc, double), contract=contract)
job = Job("calc", contract, plan=plan)
print(job.run(2).value)  # {'value': 6}

# 带子 Job 的 Job 就是原来的 Goal：同一套调度器，只是成功策略不同。
left = Job("left", contract, plan=Plan.sequence("left", (inc,), contract=contract))
right = Job("right", contract, plan=Plan.sequence("right", (double,), contract=contract))
goal = Job.parallel("pick", contract, (left, right), success=Success.all())
print(goal.run(1).ok)  # True
```

关键规则：

- `Contract.capabilities` 是需求；指令上的 `capabilities=` 是提供的能力，
  执行前先协商。
- `SessionScope` 提供层级 session，例如 `robot-a/pick/attempt-2`。
- checkpoint 写在 `Job` 边界；resume 跳过已完成节点，并拒绝未声明的副作用。
- join 策略只有 `Success.all()`、`any()`、`quorum(k)` 和 `when(predicate)`。
  RACE、saga 补偿和分布式事务是明确的非目标。
- `compile_plan(obj)` 把 `Instr`、`Plan` 或 `Job` 编译成带稳定 digest 的
  `Compiled` 视图。

## CLI

v1 只保留两个命令：

```bash
nexus check
nexus train --env toy --episodes 200 --steps 1 --out policy.json
nexus train --algo grpo --env toy --episodes 20 --group-size 4
nexus train --env gym:CartPole-v1 --episodes 100 --steps 200
python -m nexus.cli check --json
```

`--algo` 选择同一个 `Policy` 引擎的 `ppo` 或 `grpo` 模式；
`--policy mlp` 启用小型纯 Python 网络，默认是 `linear`。

## VLA / WAM

VLA / WAM 名字是适配器槽位，不包含模型权重。注册真实工厂即可把槽位升级为
可用的后端：

```python
from nexus import HTTPVLAModel, VLARegistry

vla = VLARegistry()
vla.register("openvla", lambda: HTTPVLAModel("http://127.0.0.1:8000/act"))
print(VLARegistry().list())  # ['gr00t', 'lingbot-vla', 'openvla', 'pi0']
```

`slot` 表示可发现、可加载；没有注册工厂时，`infer()` / `predict()` 会给出
明确错误，它**不**代表仓库自带权重。`planned` 表示还没有适配器实现。

## 验证

```bash
python -m unittest discover -s tests -v
python -m nexus.cli check
python examples/quickstart.py
python examples/plan_task.py
python examples/goal_dag.py
```

CI 覆盖 Python 3.9–3.13，以及 Gym、示例、打包和 wheel 安装冒烟测试。

## 文档

- [README (English)](README.md)
- [RFC-0001：架构](docs/rfc/RFC-0001-Architecture.md)
- [ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [实现说明](docs/IMPLEMENTATION_NOTES.md)
- [发布流程](docs/RELEASING.md)
- [CHANGELOG.md](CHANGELOG.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)

## 贡献

欢迎 issue 和 PR。核心保持纯标准库、支持 Python 3.9+、为行为修复补回归测试，
并且不要超出 `slot` / `planned` 声明后端能力。

## 一个 star 的帮助

NexusAI 是一个小型、单人维护的项目。如果这层运行时为你省了时间，一个 star
能让更多机器人和 Agent 开发者找到它。⭐

## License

MIT，见 [LICENSE](LICENSE)。
