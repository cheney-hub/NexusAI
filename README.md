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

> 当前版本 `0.8.1` 是**可运行、可安装、可验证的内核**：在 v0.7 的状态/chunk/能力/checkpoint 契约之上，新增可选的语义计划层：`Instruction → Action → Behavior → Task → Goal → Instruction` 的递归组合，编译到同一个 Graph Runtime。Goal 支持多任务成功判定与任务级 DAG 调度。语义分层、执行扁平化；全部为增量 API，v0.5/v0.6/v0.7 调用保持不变。VLA/WAM 权重与机器人驱动仍由外部后端提供；状态表明确区分 `slot` 与 `planned`。

文档：[RFC-0001](docs/rfc/RFC-0001-Architecture.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [实现说明与调研来源](docs/IMPLEMENTATION_NOTES.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)。零强制依赖，Python 3.9+，MIT 许可证。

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
nexus check                              # 安装自检：验证图并跑一个 smoke graph
nexus describe                           # 打印示例图的结构（JSON）
nexus backends                           # 列出后端状态
nexus backends --json                    # JSON 输出，便于脚本消费
nexus train --env toy --episodes 200 --steps 1 --out policy.json
nexus train --env gym:CartPole-v1 --episodes 100 --steps 200
nexus train --env toy --policy mlp --hidden 32 --hidden 16 --episodes 200
nexus backends --category wam --json          # 只看 WAM 插槽与能力
nexus backends --capability rtc --json        # 按能力过滤
nexus wam --slots                             # WAM 适配器插槽
nexus wam --list-programs                     # WAM 交互程序
nexus wam --demo --program joint              # 零依赖组合 WAM smoke test
nexus plugins                                 # 发现 nexus.vla / nexus.wam entry points
nexus plan --describe                          # 编译 v0.8 语义计划并输出图描述
nexus goal --describe                          # 编译 v0.8.1 多任务 Goal 并输出图描述
nexus grpo --env toy --episodes 10 --group-size 4
```

`--policy mlp` 使用零依赖的纯 Python 策略网络；默认 `linear` 保持向后兼容。`--no-normalize-advantage` 可关闭按 minibatch 的优势归一化。CLI 默认使用更适合连续控制调参的 `lr=0.01`、`epochs=10`、`value-lr=0.0005`、`ent-coef=0.01`，也可用同名参数覆盖。

CI 对应的是 `python -m nexus.cli check`、短 `train` smoke test，以及一个 Gymnasium 训练 job。

## Backend status

来源：`nexus.backends.TARGET_BACKENDS`，测试 `tests/test_backends.py` 保证文档与代码一致。

| Backend | 类别 | 状态 | 入口 |
| --- | --- | --- | --- |
| LingBot-VLA | VLA | `slot` | `VLARegistry.load("lingbot-vla")` |
| OpenVLA | VLA | `slot` | `VLARegistry.load("openvla")` |
| π0 | VLA | `slot` | `VLARegistry.load("pi0")` |
| NVIDIA GR00T | VLA | `slot` | `VLARegistry.load("gr00t")` |
| OpenWAM | WAM | `slot` | `WAMRegistry.load("openwam")` |
| Fast-WAM | WAM | `slot` | `WAMRegistry.load("fast-wam")` |
| NVIDIA Cosmos 3 | WAM | `slot` | `WAMRegistry.load("cosmos3")` |
| LaWAM | WAM | `slot` | `WAMRegistry.load("lawam")` |
| Long-WAM | WAM | `slot` | `WAMRegistry.load("long-wam")` |
| RLinf | Training | `planned` | 并行 runtime/worker 接口已落地，训练后端待接入 |
| LeRobot | Robotics | `planned` | 待接入 |
| IsaacLab | Simulation | `planned` | 待接入 |

`slot` = 可发现、可加载的适配器插槽；未注册真实工厂时 `infer()` / `predict()` 会明确报错。它**不是**已经内置的模型权重。`planned` = 尚无后端接入代码。`BackendSpec.capabilities` / `.programs` 可被 CLI 与代码查询，例如 `supports("rtc")`、`wam_slots()`。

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

`PPO` 保留为零依赖教学版；`PPOEngine` 增加 critic、GAE、按 minibatch 的优势归一化、熵正则、可选 MLP、原生 Gymnasium 语义和 JSON checkpoint。

```python
from nexus import PPOEngine

engine = PPOEngine(
    n_actions=3, lr=0.1, gamma=0.99, lam=0.95,
    epochs=4, minibatch_size=32, hidden_sizes=(32,), seed=7,
)
stats = engine.learn(env, episodes=200, max_steps=200)

engine.update([{
    "state": [1.0], "action": 2, "reward": 1.0,
    "next_state": [0.0], "terminated": True, "truncated": False,
}])

engine.save("policy.json")          # 自动创建父目录
engine = PPOEngine.load("policy.json")
```

`stats` 包含 `updates`、`baseline`、`mean_return`、`mean_advantage`、`advantage_std`、`truncated` 等。checkpoint v2 兼容 v1 读取。

### Gymnasium：原生 5 元组语义

```python
from nexus import PPOEngine
from nexus.learning.gym_env import GymEnvAdapter

env = GymEnvAdapter("CartPole-v1", seed=7)
observation, info = env.reset()                       # 现代 reset
next_obs, reward, terminated, truncated, info = env.step(0)  # 现代 step

engine = PPOEngine(n_actions=env.n_actions, hidden_sizes=(32,))
stats = engine.learn(env, episodes=50, max_steps=200)
```

`PPO.learn()` 同时接受旧的 `reset()->obs` / `step()->4-tuple`。区别很重要：只有 `terminated` 会停止价值自举；`truncated` 只是时间限制，下一状态仍有价值。

完整示例：

```bash
python examples/gym_ppo.py --env CartPole-v1 --episodes 50 --steps 200
```

### `VLARegistry` — VLA 适配器与真实 HTTP 后端

内置四个名字仍是插槽，但可以注册真实适配器：

```python
from nexus import Graph, FunctionNode, HTTPVLAModel, VLARegistry

vla = VLARegistry()
vla.list()   # ['gr00t', 'lingbot-vla', 'openvla', 'pi0']

model = HTTPVLAModel(
    "http://127.0.0.1:8000/act",
    instruction="pick up the fork",
    unnorm_key="bridge_orig",
)
vla.register("openvla", lambda: model)

graph = Graph("vla")
graph.add_node(FunctionNode(lambda obs: vla.load("openvla").infer(obs), name="policy"))
graph.connect("observation", "policy", key="obs")
print(graph.run({"observation": {"image": [[0, 0, 0]]}}))
```

`HTTPVLAModel` 只使用标准库，兼容官方 OpenVLA 部署服务的 `{"image", "instruction", "unnorm_key"} -> {"action"}` 契约，也能消费 `actions` 形式的 action chunk。π0 WebSocket、GR00T ZMQ 等真实模型仍需安装上游包并运行其服务；NexusAI 不会用假实现冒充。

完整示例：

```bash
python examples/openvla_http.py --endpoint http://127.0.0.1:8000/act \
  --instruction "pick up the fork" --unnorm-key bridge_orig
```

### `ComposedWAM` — 可组合的世界-动作模型

参考 OpenWAM 的 composable programs 与近期 WAM 研究，NexusAI 把未来预测分支和动作专家拆成两个接口，再用 `WAMProgram` 组合，而不是内置一个假装可用的大模型：

```python
from nexus import (
    ComposedWAM, FunctionActionExpert, FunctionFuturePredictor,
    WAMProgram, WAMRegistry,
)

future = FunctionFuturePredictor(
    lambda obs, *, denoise_steps=None, previous=None, **kw: {
        "frame": "refined" if previous else "coarse",
        "latents": [1.0, 0.5],
    }
)
action = FunctionActionExpert(
    lambda obs, *, future=None, latents=None, **kw:
        [[0.8, 0.2] if future is not None else [1.0, 0.0]]
)
model = ComposedWAM(future, action, progressive_steps=(2, 4))

model.predict({"image": [[0]]}, program=WAMProgram.JOINT)
model.predict({"image": [[0]]}, program=WAMProgram.VIDEO_THEN_ACTION)
model.predict({"image": [[0]]}, program=WAMProgram.ACTION_THEN_VIDEO)
model.predict({"image": [[0]]}, program=WAMProgram.DECOUPLED)
model.predict({"image": [[0]]}, program=WAMProgram.IDM)   # 逆动力学：仅动作
model.predict({"image": [[0]]}, program=WAMProgram.FDM)   # 正动力学：仅未来
model.predict({"image": [[0]]}, program=WAMProgram.FAST)  # 使用缓存 latent 跳过未来生成

wam = WAMRegistry()
wam.list()   # ['cosmos3', 'fast-wam', 'lawam', 'long-wam', 'openwam']
```

`WAMPrediction` 同时返回 `actions` / `future` / `latents` / `metadata`。`progressive_steps` 实现由粗到细的Future refinement，`fast` 程序复用上一次的 latents。真实视频扩散 backbone 或动作专家需通过 `WAMRegistry.register()` 或 entry point 提供。

### 实时 chunk：ensembling 与 async prefetch

π0 RTC 类工作强调：慢模型预测下一个 chunk 时机器人仍需按控制频率行动。`TemporalEnsembler` 合并重叠 chunk，新 chunk 权重更高；`AsyncPrefetcher` 在后台线程执行下一次推理；`RealtimePolicy` 把两者包起来：

```python
from nexus import FunctionWAMModel, RealtimePolicy, TemporalEnsembler

ensembler = TemporalEnsembler(decay=0.5)
ensembler.add([[0.0, 0.0], [0.0, 0.0]])   # 旧预测
ensembler.add([[1.0, 1.0], [1.0, 1.0]])   # 新预测
action = ensembler.next()                 # 两个 chunk 的加权融合

with RealtimePolicy(
    FunctionWAMModel(lambda obs, **kw: [[1.0, 1.0], [1.0, 1.0]]),
    prefetch=True,
) as policy:
    policy.prefetch({"image": next_observation})  # 在动作执行时预取
    action = policy.act({"image": current_observation})
```

完整示例：`python examples/wam_composed.py`。

### v0.7：会话状态、chunk 执行策略与可恢复检查点

长时机器人任务不再共享一个隐式 latent 槽。`ComposedWAM` 现在按 `session` 缓存 latent，并提供 `reset()`、`state_dict()` / `load_state_dict()`；没有缓存时可通过 `latent_fallback` 显式降级。`ChunkExecutionPolicy` 把已提交前缀、唯一在途 chunk、陈旧判定、队列背压、融合和 fallback 汇成一个对象，`ChunkDecision` 返回每一步的来源与统计：

```python
from nexus import ChunkExecutionPolicy, ComposedWAM, WAMProgram

model.predict(obs, program=WAMProgram.FAST, session="arm-left")  # 独立 latent
model.reset("arm-left")

policy = ChunkExecutionPolicy(
    lambda obs: [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]],
    chunk_size=3, stale_after=0.5, fallback=lambda obs: [0.0, 0.0],
)
decision = policy.step({"image": obs})
print(decision.to_dict())  # source / committed / stale / fallback ...
```

能力协商与 runtime 协议也是可选的：`VLARegistry.load(..., require_capabilities=("action-chunk",))` 会在加载时给出类型化 `CapabilityError`；`HTTPVLAModel` 只有显式 `chunked=True` 时才声明 `action-chunk`。`Graph.describe(include_specs=True, include_digest=True)` 暴露节点元数据与结构摘要，外部 runtime 通过 `Graph.node_inputs()` 取输入，不再依赖私有字段。`PPOEngine` / `GRPO` 的 JSON checkpoint 现在原子写入并包含 RNG 与步数/回合计数，旧 checkpoint 仍可读。完整示例：`python examples/contract_first.py`。

### v0.8：语义计划层（编译到 Graph）

v0.8 把“指令 / 动作 / 行为 / 任务 / 提升为指令”做成**可选语义层**，不是新的执行引擎。所有 `Action` / `Behavior` / `Task` 最终都编译成 `Graph`，继续由 `LocalRuntime` / `ClusterRuntime` / 外部 runtime 执行。

```python
from nexus import (
    Action, Behavior, Contract, Effect, ExecutionPolicy,
    FunctionInstruction, QoS, Task, promote_task,
)

sense_contract = Contract("sense", inputs={"value": "int"}, outputs={"features": "list"})
act_contract = Contract("act", inputs={"features": "list"}, outputs={"value": "int"})
task_contract = Contract(
    "pick", inputs={"value": "int"}, outputs={"value": "int"},
    effects=(Effect("send_command", target="arm-left", idempotency_key="pick-1"),),
    qos=QoS(idempotency="key"),
)

sense = FunctionInstruction(lambda value: {"features": [value]}, contract=sense_contract, name="sense")
act = FunctionInstruction(lambda data: {"value": data["features"][0] + 1}, contract=act_contract, name="act")
behavior = Behavior.sequence("pick", (Action.sequence("sense-act", (sense, act)),), contract=task_contract)
task = Task("pick", task_contract, behavior, policy=ExecutionPolicy(replay="from_checkpoint"))

result = task.run(1, session="robot-left", checkpoint="ckpt/pick.json")
instruction = promote_task(task, strict=True)  # 契约闭合后才允许提升为指令
```

关键约束：

- `Contract.capabilities` 表示**要求的能力**，`FunctionInstruction(capabilities=...)` 表示后端**提供的能力**；`Task.run()` 在执行前调用 `negotiate()`，失败不会产生外部副作用。
- `SessionScope` 将 session 变成层级路径（`robot-left/pick/attempt-2`），配合 v0.7 的 `StateStore` 隔离状态。
- checkpoint 只在 Task 边界写入，记录 `plan_digest`、`completed` 节点、输出、RNG/session state 与 effect ledger。恢复时跳过已完成节点；有未声明幂等/补偿的副作用时拒绝恢复。
- `promote_task(strict=True)` 要求输入输出 schema、终止性、session state 和副作用守卫齐全，否则抛 `PlanValidationError`。
- `Behavior.parallel(join=...)` 支持 `all` / `any`；`Bind` 支持显式端口与字段投影。RACE / QUORUM、Goal 调度与 saga 补偿仍不在 P0 范围内。

完整示例：`python examples/plan_task.py`。

### v0.8.1：Goal 多任务调度

`Goal` 位于 `Task` 之上，把多个任务组织成任务级 DAG，并用成功策略判定整体成败；它同样编译到 `Graph`，不是第二套调度器。

```python
from nexus import Behavior, Contract, FunctionInstruction, Goal, GoalSuccess, Task

contract = Contract("pick", inputs={"value": "int"}, outputs={"value": "int"})

def make_task(name, fn):
    step = FunctionInstruction(fn, contract=contract, name=name)
    return Task(name, contract, Behavior.sequence(name, (step,), contract=contract))

sense = make_task("sense", lambda v: {"value": v + 1})
act = make_task("act", lambda v: {"value": v * 2})

# 串行 DAG: sense -> act
goal = Goal.sequence("pick", contract, (sense, act))
result = goal.run(1, session="robot-left")  # ok=True, results 含每个 TaskResult

# 并行 QUORUM：三个任务中至少两个成功即可
parallel = Goal.parallel(
    "quorum", contract, (sense, act, make_task("neg", lambda v: {"value": -v})),
    success=GoalSuccess.quorum(2),
)
```

关键约束：

- 成功策略支持 `all` / `any` / `quorum(k)` / `when(predicate)`。单个任务失败会被捕获为 `TaskResult(ok=False)`，`any`/`quorum` 可据此从其余任务成功。
- 任务级 `Bind` 边形成 DAG；下游任务收到上游的业务值（自动解包 `TaskResult`），join 节点仍持有完整结果。
- session 路径按层级展开为 `robot-left/pick/attempt-1/sense`，状态与 checkpoint 天然隔离。Goal checkpoint 记录任务级 cursor，恢复时跳过已完成节点。
- `promote_goal(strict=True)` 复用 `promote_task` 的安全守卫，契约闭合的 Goal 可作为 Instruction 再次组合。
- RACE 因线程 runtime 无法取消在途节点而**不提供**；saga 补偿仍在 P1 范围外。

完整示例：`python examples/goal_dag.py`，CLI：`python -m nexus.cli goal --describe`。

### 扩展性：并行 Graph 与并行 rollout

`ClusterRuntime`（也叫 `ThreadRuntime`）现在会按依赖层并发执行无依赖节点，而不是抛出 `NotImplementedError`；`ParallelRollout` 用多个环境 worker 收集可直接喂给 `PPOEngine.update()` 的 transition：

```python
from nexus import BanditEnv, ClusterRuntime, FunctionNode, Graph, ParallelRollout, PPOEngine

graph = Graph("parallel")
graph.add_node(FunctionNode(lambda: 1, name="left"))
graph.add_node(FunctionNode(lambda: 2, name="right"))
graph.add_node(FunctionNode(lambda left, right: left + right, name="sum"))
graph.connect("left", "sum")
graph.connect("right", "sum")
print(graph.levels())                            # [['left', 'right'], ['sum']]
print(graph.run(runtime=ClusterRuntime(workers=2)))

policy = PPOEngine(n_actions=3, seed=7)
batch = ParallelRollout(
    lambda seed=None: BanditEnv(seed=seed), policy, workers=2, seed=7
).collect(episodes=8, max_steps=1)
print(batch.stats())
```

这是进程内线程池：VLA 客户端和节点无需可 pickle。真正的多机/多 GPU 分布式后端仍应作为外部 runtime 实现并注入 `graph.run(runtime=...)`。完整示例：`python examples/parallel_runtime.py`。

### `GRPO` — 组相对策略优化

`GRPO` 不再只是占位类。它用同一组 rollout 的回报做相对优势，保留 PPO 的 clipped surrogate，并加入相对更新前策略快照的 KL 惩罚；checkpoint 格式为 `nexus-grpo-v1`：

```python
from nexus import GRPO

engine = GRPO(n_actions=3, group_size=4, lr=0.02, epochs=2, seed=7)
stats = engine.learn(env, episodes=20, max_steps=20)
engine.save("grpo.json")
```

`nexus grpo --env toy ...` 和 `python examples/grpo_bandit.py` 可直接运行。该实现是零依赖教学/接线版本，不是大规模分布式 GRPO 训练器。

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
python examples/gym_ppo.py --episodes 5 --steps 20   # 需 .[gym]
python examples/wam_composed.py
python examples/parallel_runtime.py
python examples/grpo_bandit.py
nexus wam --demo --program joint
nexus grpo --episodes 3 --steps 1
```

GitHub Actions 在 Python 3.9–3.13 上运行单元测试、CLI、示例，并单独验证 packaging 与 Gymnasium 环境。

## 调研依据

实现参考了官方/一手资料，详见 [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md)：

- [Gymnasium Env API](https://gymnasium.farama.org/api/env/)
- [Gymnasium migration guide](https://gymnasium.farama.org/v1.3.0/introduction/migration_guide/)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details)
- [Python Packaging Guide / PEP 639](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
- [OpenVLA deployment server](https://github.com/openvla/openvla/blob/main/vla-scripts/deploy.py)
- [openpi remote inference](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md)
- [NVIDIA Isaac GR00T policy docs](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/policy.md)
- [OpenWAM: composable world-action models](https://openwam.stanford.edu/)
- [Real-Time Action Chunking](https://www.pi.website/research/real_time_chunking)
- [RLinf: unified RL infrastructure for VLA](https://rlinf-vla.github.io/)
- [LeRobot v0.7.0](https://huggingface.co/blog/lerobot/lerobot-release-v070)
- [IsaacLab RL post-training](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/rl_examples.html)
- WAM papers: DreamZero (2602.15922), Efficient-WAM (2606.10040), Faster-WAM (2608.02365), HiLo-WAM (2611.05023), G0.7 (2611.31822)

## 路线图

- [x] Graph Runtime（拓扑执行、校验、诊断、runtime 接口）
- [x] `trainer.fit()` / `PPO.learn()` / `PPO.update()` 可运行
- [x] `PPOEngine`：critic、GAE、minibatch、优势归一化、MLP、checkpoint
- [x] 原生 Gymnasium 5 元组与终止/截断区分
- [x] VLA 注册表、插槽机制、HTTP 适配器、action chunk
- [x] CLI、CI（3.9–3.13）、packaging 验证、MIT 许可证、端到端管线
- [x] 可组合 WAM 接口：future/latent、action expert、7 种交互程序与渐进式 refinement
- [x] 实时 chunk：temporal ensembling、async prefetch、`RealtimePolicy`
- [x] `ClusterRuntime` 线程级并行 + `ParallelRollout` worker 池
- [x] `GRPO` 零依赖实现与 CLI / checkpoint
- [x] entry point 插件发现与能力感知后端目录
- [x] 会话级 WAM latent/state 存储与快照恢复
- [x] 显式 `ChunkExecutionPolicy`：提交前缀、在途 chunk、陈旧/截止时间、fallback
- [x] 能力协商、runtime 协议/注册表与公开 `Node.spec()` / `Graph.node_inputs()`
- [x] 原子、可迁移 checkpoint：RNG、步数/回合计数与旧格式兼容
- [x] 语义计划层：`Contract` / `Instruction` / `Action` / `Behavior` / `Task` / `promote_task`
- [x] 编译到 Graph：显式绑定、并行 join、能力协商、层级 session 与 Task 边界恢复
- [x] Goal 多任务成功判定（all/any/quorum/custom）与任务级 DAG 调度（v0.8.1 P1）
- [ ] saga 补偿与分布式事务（需要显式取消与资源所有权语义）
- [ ] 用真实 VLA/WAM 后端权重/驱动替换插槽（需要上游模型与硬件）
- [ ] 接入 RLinf / LeRobot / IsaacLab 的真实训练后端
- [ ] 多进程 / 多机 GPU runtime（当前为线程级并行，可注入外部 runtime）
- [ ] Agent / Robot 与图运行时的深度集成（对应 Deploy Everywhere）

## License

MIT — 见 [LICENSE](LICENSE)。
