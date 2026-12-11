# 实践：用 NexusAI 驱动最低成本开源机械臂（SO-101 Follower）

本目录给出一个**可直接运行**的落地方案：把 NexusAI 作为上层“任务/控制编排层”，把一台最低成本、全开源的机械臂作为执行层，完成一个真实需求——**桌面分拣/上料：把工位上的小零件从“来料区”搬运到“成品托盘”**。

> 结论先行：在“**真正可买到、硬件+软件均开源、成本可核算**”的机械臂里，**SO-101（follower 单臂）**是目前成本最低且生态最成熟的选择之一：官方 BOM **$121.94（美区，未含 3D 打印耗材/运费税）**，硬件 Apache-2.0，软件可用 Hugging Face LeRobot（Apache-2.0）。  
> 价格与 BOM 来源：TheRobotStudio/SO-ARM100 README（拉取日期 2026-12-11）：https://github.com/TheRobotStudio/SO-ARM100 （见 “Sourcing Parts / Parts for One Follower Arm” 表格，Total $121.94）

---

## 1. 为什么选 SO-101（成本最低的开源可落地方案）

### 候选对比（同口径：单臂、可复现、开源）

| 方案 | 单臂约价（来源口径） | 自由度/负载 | 开源情况 | 结论 |
|---|---:|---|---|---|
| **SO-101 follower（推荐）** | **$121.94**（官方 BOM，US） | 6 DoF（5 臂+1 夹爪），桌面级 | 硬件 STL/装配开源（Apache-2.0），软件 LeRobot 开源 | **成本最低且可直接买件/打印/跑通** |
| Koch v1.1（低成本臂） | ~$199 BOM（仓库 README） | 6 DoF | Apache-2.0（硬件/说明） | 也便宜，但生态/文档成熟度略逊于 SO-101+LeRobot |
| AM-ARM200 follower | ~$243（仓库 BOM） | 6+1 DoF，1 kg 负载，52 cm | 开源（LeRobot/AlohaMini 兼容） | 能力更强，但不是“最低成本” |
| OpenArm（双臂人形） | $6,500（整套双臂） | 人形双臂 | 开源 | 能力强但成本完全不在同一量级 |
| 低于 $100 的 DIY（如 $100 ESP32 5 轴原型） | <$100（自采件） | 多为玩具级/精度与负载有限 | 多为个人开源 | 便宜但缺乏稳定 BOM/社区/控制栈，不适合作为可复现落地基线 |

**选型理由（SO-101）**：价格可审计（逐项 BOM）、全球可采购（US/EU/CN/JP 链接）、3D 打印件齐全、与 LeRobot 开箱即用、社区活跃；对“实际需求落地”而言，总拥有成本和风险最低。

---

## 2. 实际需求（真实可落地）

**场景**：小批量桌面产线/实验台的“来料 → 成品托盘”分拣上料。  
**目标**：相机看到来料区有零件时，机械臂抓取并放入固定托盘位；无料则待机；失败可安全重试/恢复。

- 硬件：SO-101 follower 单臂（6×STS3215 7.4V，1/345）+ Waveshare 总线舵机驱动板 + 5V 电源 + 3D 打印件 + 夹具/桌面固定。
- 感知：一枚 USB/网络摄像头俯拍来料区（可选；MVP 可用固定点位）。
- 物料：5–20 g 小零件（螺母、胶囊、PCB 小板等），托盘 2–4 个槽位。
- 节拍：~6–10 s/件（桌面级，非工业高速）。
- 验收：连续 20 次抓放，成功率 ≥ 90%；异常（超时/检测为空/抓取失败）不损坏设备、可恢复。

**为什么这是“实际需求”而非演示**：小批量打包、电子装配前上料、实验室样品分装都存在同构的“检测-抓取-放置-计数”流程，且对成本极敏感（$120 级机械臂可接受）。

---

## 3. NexusAI 在这里怎么用（关键价值）

NexusAI 在本项目中的定位：**机器人任务的大脑/编排层（stdlib-only）**，负责把“感知→决策→动作→记录→恢复”组织成可审计、可恢复、可替换后端的执行图；底层电机/运动学由 LeRobot/舵机 SDK 执行。

| 实际问题 | NexusAI 能力 | 本方案中的用法 |
|---|---|---|
| 步骤易漏/难维护 | `Graph`/`FunctionNode` 显式数据流 DAG | 把 `detect → plan_pick → execute → verify` 编成图，依赖清晰 |
| 掉电/进程崩溃后重跑会重复动作 | `Job` + `JsonCheckpointStore` 检查点/恢复 | 每件完成后落盘；`resume` 从未完成步骤继续（配合幂等/计数） |
| 设备/模型可替换 | `VLA`/`WAM`/`Registry` 适配器槽 | 先用固定点位策略；后续无缝换成 LeRobot policy / HTTP VLA |
| 实时控制与慢推理的节奏错配 | `ChunkPolicy`/`AsyncPrefetcher`/`TemporalEnsembler` | 推理慢时预取动作块，控制循环按 tick 消费，避免卡顿 |
| 远端推理不稳定 | `HTTPVLA` 超时/重试/错误归一 | 远端模型 429/5xx/超时按可配置策略重试或降级 |
| 现场要可观测/可审计 | 结构化错误 + 结果/trace | 每步输出动作、置信度、计数，失败可定位 |
| 多工位扩展 | `ClusterRuntime` 并行 | 多条工位流水线并行执行（同一套 Job 定义） |

> 边界（诚实）：NexusAI **不**提供电机驱动、逆运动学、相机标定、视觉模型权重；这些由 LeRobot/Feetech SDK/OpenCV/模型服务承担。NexusAI 负责**可靠地组织与运行**这些能力。

---

## 4. 系统架构（落地视图）

```
┌─────────────┐     ┌──────────────────────────────────────────┐
│ USB Camera  │────▶│ detect()  (OpenCV/颜色阈值/YOLO，按需)    │
└─────────────┘     └──────────────┬───────────────────────────┘
                                   │ {found, pose, confidence}
┌──────────────────────────────────▼───────────────────────────┐
│                    NexusAI 编排层 (本项目)                     │
│  Graph/Job: detect → plan → safety_check → execute → verify  │
│  - JsonCheckpointStore: 断点续跑/幂等                        │
│  - HTTPVLA/ChunkPolicy: (可选) 远端策略+动作块预取            │
│  - 结构化错误/重试: 超时、空检、抓取失败                      │
└──────────────────────────────────┬───────────────────────────┘
                                   │ joint targets / waypoints
┌──────────────────────────────────▼───────────────────────────┐
│ LeRobot / Feetech STS3215 总线驱动 (Waveshare Servo Driver)  │
└──────────────────────────────────┬───────────────────────────┘
                                   ▼
                           SO-101 follower 机械臂
```

---

## 5. 目录内容

- `README.md`：本说明（选型 + 需求 + 架构 + 接线/运行）。
- `pick_place_nexus.py`：**可直接运行的离线仿真**（无硬件也能跑）——用 NexusAI Graph/Job/Checkpoint 编排完整抓放流程，并演示断点恢复；硬件接入点已用函数边界隔离。
- `so101_adapter.py`：硬件适配层（`SimArm` 仿真 / `So101LeRobotArm` 真机占位，按 LeRobot API 接入）。
- `run_demo.ps1`：一键运行仿真与“崩溃后恢复”演示。

---

## 6. 快速运行（无需硬件，Windows PowerShell）

在仓库根目录（已安装/可导入本仓库的 `nexus`）执行：

```powershell
cd C:\Users\User\Downloads\NexusAI_Integrated_v1
python -B .\实践\pick_place_nexus.py --simulate --parts 3
# 演示断点恢复（第一次“崩溃”后继续）
python -B .\实践\pick_place_nexus.py --simulate --parts 3 --crash-after 1
python -B .\实践\pick_place_nexus.py --simulate --parts 3 --resume
```

预期：输出每件的检测/规划/执行/验收结果；第二次运行因 `--resume` 从检查点继续，不会重复已完成的件数。

---

## 7. 接入真实 SO-101（硬件步骤）

1. **采购/打印**：按上方 SO-101 BOM 购买 6×STS3215(7.4V 1/345)、舵机板、5V 电源、线材、夹具；打印 `Follower` STL（见 SO-ARM100 仓库）。
2. **组装+校准**：按 LeRobot SO-101 文档完成装配与标定：https://huggingface.co/docs/lerobot/so101
3. **安装 LeRobot（真机侧）**：
   ```bash
   pip install -U lerobot
   ```
4. **替换适配器**：在 `pick_place_nexus.py` 中把 `SimArm()` 换成 `So101LeRobotArm(port="COMx", robot_id="my_so101")`（见 `so101_adapter.py`），并按现场标定四个位姿：`HOME / PICK / PLACE / SAFE`。
5. **视觉（可选）**：把 `detect_part()` 从“模拟检测”换成 OpenCV 颜色/轮廓或 YOLO；输出 `{found, x, y, confidence}` 即可，NexusAI 图不变。

> 安全：首次上电用低扭矩/低速；确保急停（断电）可达；工作半径内无人手。

---

## 8. 成本核算（单臂落地，BOM 口径）

| 项目 | 金额 |
|---|---:|
| SO-101 follower 零件（官方 BOM，US） | $121.94 |
| 3D 打印耗材（~$20/kg PLA，约 0.4 kg） | ~$8 |
| USB 摄像头（可选，桌面款） | ~$15 |
| **合计（不含运费/税/已有人手工具）** | **~$145** |

这就是“最低成本、代码开源、可实际跑通”的完整机械臂落地基线；NexusAI 让这套低成本硬件具备**可编排、可恢复、可观测、可换后端**的工程能力。