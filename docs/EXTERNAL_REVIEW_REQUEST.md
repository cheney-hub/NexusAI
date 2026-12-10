# NexusAI v1.0.0 外部 AI 评审请求（可直接粘贴）

你是一位资深开源基础设施评审专家。请**从 GitHub 公开仓库获取 NexusAI 项目资料**，对已发布的 `v1.0.0` 做一次深度评审。

## 一、如何获取资料（无需登录/密钥）

- 仓库主页：https://github.com/cheney-hub/NexusAI
- 目标版本：tag `v1.0.0`（annotated tag object `f12e802548a1f2f5ebb500522dcdb65c7335f5fc`，指向 commit `e591efb57a08ec08db6bf98ef9c5725630bfccab`）
- 可直接读取的原始文件：
  - README.md：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/README.md
  - CHANGELOG.md：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/CHANGELOG.md
  - pyproject.toml：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/pyproject.toml
  - docs/ARCHITECTURE.md：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/docs/ARCHITECTURE.md
  - docs/IMPLEMENTATION_NOTES.md：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/docs/IMPLEMENTATION_NOTES.md
  - docs/rfc/RFC-0001-Architecture.md：https://raw.githubusercontent.com/cheney-hub/NexusAI/v1.0.0/docs/rfc/RFC-0001-Architecture.md
- 也可以整仓获取：`git clone https://github.com/cheney-hub/NexusAI.git && git checkout v1.0.0`
- 文件树 API：https://api.github.com/repos/cheney-hub/NexusAI/git/trees/v1.0.0?recursive=1

## 二、项目定位与硬约束（评审时必须遵守，不要建议违反）

- 零强制第三方依赖；core 为 stdlib-only；Python 3.9–3.13。
- v1 语义模型固定为 `Instr` + `Plan` + `Job`；`Task`/`Goal`/`Action`/`Behavior` 等旧名仅为 lazy compatibility shim，不是第二套实现。
- 单一 `Registry`、单一 capability authority、单一 checkpoint authority、单一 `Policy` engine、单一 `ChunkPolicy` 状态机。
- CLI canonical 命令只有 `check` 和 `train --algo ppo|grpo`。
- VLA/WAM 后端状态语言必须准确：`slot` = 可发现可加载但无内置权重，`planned` = 尚无适配器。不得宣称已实现 MCP/A2A、真实 VLA/WAM 模型栈、π0/GR00T/RTC/FSDP。
- 不做 RACE、saga compensation、分布式事务、取消语义。
- 完成定义：`nexus/` LOC ≤ 5,200；canonical `__all__` ≤ 25；`import nexus` 加载 ≤ 10 个子模块；80 个测试通过；无重复 registry/capability/checkpoint 实现。

## 三、请输出

1. **闪光点**：哪些设计值得保留（给出文件:行号）。
2. **缺点/风险**：按严重度排序，给出 `file:line`、复现方式、影响。
3. **低风险优化**：仅给可作为 post-tag commit 的补丁——不改既有语义、不加依赖、不重写 tag；按优先级列出。
4. **扩展思路**：未来版本可做的轻量方向（不实现复杂协议）。
5. **独立验证**：给出你实际运行的命令与结果；无法运行则说明原因。

## 四、建议优先关注的区域

- 正确性：`checkpoint/resume`、`capability` 协商、运行时导入顺序、学习层 checkpoint 往返、`ChunkPolicy` 失败与 kwargs 路径、`WAM._accepts()`、CLI `--policy` 语义。
- 文档与代码一致性：`CHANGELOG.md` 发布状态、README/ARCH 的 `slot/planned` 表述、RFC 兼容政策、示例 docstring。
- 发布工程：CI tag 触发、wheel 安装冒烟、产物归档、sdist 内容、`py.typed`。
- Python 3.9 兼容：版本比较、`entry_points()` 双分支、独立进程导入冒烟。
