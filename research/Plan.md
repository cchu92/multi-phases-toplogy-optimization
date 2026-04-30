# Plan

## 当前计划

### 当前激活的里程碑
- `Milestone 1: 范围冻结与 JAX 基架搭建`

### 为什么当前是这个阶段
- 已完成的前置条件：
  - 论文 PDF、抽取后的 `full.md` 和图像资产已定位到 `data/`；
  - 参考仓库 `jax-fem` 已定位到外部路径，并已确认其包结构与最小调用方式；
  - `jax_grad_top_v1` 已存在，并已接入 `jax-fem` editable install 与最小 smoke test。
- 当前必须优先推进的 gap：
  - 整个 optimization reproduce 的“完成定义”与 case 边界需要先冻结；
  - 有限应变弹塑性前向实现尚未开始；
  - 当前 `petsc4py` 仍未以真实二进制包接入，smoke 依赖本地兼容层。

### 当前状态
- 当前项目处于什么阶段：Milestone 1 的基础搭建已完成，当前回合用于冻结 end-to-end optimization reproduce 的主线边界、case 选择和 phase gate，然后再把实现任务交给 Claude Code。
- 当前已经具备的入口、实现、数据或实验基础：
  - `data/.../full.md` 可作为按章节读取论文的主要文本入口；
  - 外部 `jax-fem` 仓库提供 `Problem`/`solver`/`mma` 等可复用模式；
  - `src/jax_fem_smoke.py` 可在 `jax_grad_top_v1` 中跑通最小 2D Poisson 闭环并生成 `results/smoke/jax_fem_poisson.vtu`。
- 当前已冻结的口径：
  - 使用 JAX 实现，`jax-fem` 仅作为基架/参考，不等同于论文目标算法；
  - 当前复现边界限于 `Case A -> Case B -> Case C`，即材料点验证 -> 小 2D forward -> `2D damper` 主优化算例；
  - 不进入 `3D bumper`、`profiled sheet`、多阶段工况或全文级参数扫描。
- 当前尚未达成的关键结果：
  - 还没有论文有限应变弹塑性状态更新的最小 JAX 实现；
  - 还没有 Appendix D/F 风格的有限应变验证入口；
  - 还没有主优化算例 `2D damper` 的具体完成标准和停止规则写进执行合同。

### 当前目标
- 本阶段要回答的问题：Claude Code 在接手整个 optimization reproduce 过程时，什么算完成，什么不算完成，必须按什么顺序推进？
- 本阶段要建立的闭环：`jax-fem` smoke 路径 -> phase/case 边界冻结 -> 可执行的 Claude Code 主任务合同。
- 本阶段最小可接受交付：
  - 一套明确的 `Case A / Case B / Case C` 定义；
  - 一份“完成整个 optimization reproduce 过程”的固定完成口径；
  - 一套强制 phase gate，要求 agent 不得跳步推进。

### 当前范围内
- 使用当前已接通的 `jax-fem` scaffold 作为后续论文实现基架。
- 冻结主算例为 `2D damper`。
- 冻结前置验证链路为 `Case A -> Case B -> gradient check -> Case C`。
- 记录并控制当前真实 PETSc 缺位对后续实现的影响。

### 当前范围外
- 当前回合不做论文有限应变弹塑性算法正式实现。
- `3D bumper`、`profiled sheet`、多阶段 metal-forming、成本/质量/CO2 约束实验。
- 所有大规模参数扫掠与全文级全案例复现。

### 本阶段冻结假设
- 先做 2D 和附录风格最小验证，再决定是否扩展到更复杂问题。
- 当前不修改外部 `jax-fem` 仓库，只借其 API、示例和设计模式。
- 当前允许使用本地 `petsc4py` 兼容层支撑 `jax-fem` 默认 `jax_solver` smoke 路径，但不把它当作长期正式依赖方案。
- 所谓“完成整个 optimization reproduce 过程”在当前项目中只指向 `Case C = 2D damper`，不自动扩展到全文其他主算例。

### 后续 phase gate
- Phase 0：setup/document freeze
  - done when：文档、权限、环境、smoke 路径固定。
- Phase 1：`Case A` 材料点级验证
  - done when：有限应变弹塑性更新可运行，等容塑性约束有数值证据，无 NaN。
- Phase 2：`Case B` 小规模 2D forward
  - done when：history-dependent 2D forward 闭环可运行并产出稳定结果。
- Phase 3：gradient / sensitivity check
  - done when：AD 或等价梯度链路通过最小数值检查。
- Phase 4：optimization skeleton
  - done when：toy 2D 优化问题上 objective 可下降且 design field 合理演化。
- Phase 5：`Case C = 2D damper`
  - done when：主算例优化跑通到预设终点，并给出与论文主结论的一致性/偏差分析。
- 限制：
  - 未完成当前 phase，不得跳到下一个 phase；
  - 想进入 `3D bumper` 或其他论文主算例，必须等待人工批准。

### 当前阶段执行说明
- 当前阶段的 scientific active plan 只写在本文件。
- 当前阶段的 code execution plan 只写在 `engineering/Code_Plan.md`。
- 如果改动影响长期科研定义，应先改 `research/Spec.md`。
- 如果改动只影响当前阶段任务或执行顺序，则只改本文件。

### 本阶段交付物
- 一条可复跑的 `jax-fem` 基础 smoke 路径。
- 一份关于当前依赖接入结果与真实阻塞点的记录。
- 一份关于 end-to-end optimization reproduce 的完成定义与 case 边界的固定合同。
- 可直接交给 Claude Code 的 phase-gated 执行口径。

### 退出条件
- `jax-fem` scaffold 已经能在 `jax_grad_top_v1` 中稳定跑通最小前向例子；
- “完成整个 optimization reproduce 过程”的边界、主算例和停止规则已冻结；
- 人工确认可以把后续实现委托给 Claude Code，并按 phase gate 推进。

### 当前阻塞
- 当前真实 `petsc4py` 二进制安装仍未打通：`pip install petsc4py` 回退到源码构建并因缺失可用的 `mpifort` 失败；`conda install petsc4py` 在本机的 conda 22.9 求解器上极慢，因此当前 smoke 依赖本地兼容层。

### 建议的下一步
- 把固定后的 phase gate 和完成定义写入 Claude Code 任务提示；
- 然后从 `Case A` 材料点级有限应变弹塑性验证开始，而不是直接跳到主优化算例；
- 并行记录是否需要后续单独解决真实 `petsc4py`/PETSc 安装，以支撑更复杂的求解与长期维护。

### 审核与批准机制
- AI 可以起草和修改文档、配置与实现。
- 人工负责确认 milestone 切换、验收阈值、测试集政策和科研结论。
