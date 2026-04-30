# Spec

## 文档定位
- 本文件是项目的长期稳定定义。
- 它用于固定研究目标、科学问题、成功标准、边界条件、协作规则和 milestone 含义。
- 它不记录日常实验细节；日常状态应写入 `research/Plan.md`，历史记录应写入 `research/Log.md`。

## 研究目标
- 本项目要解决的核心研究问题是：在本仓库中，以 JAX 为实现栈、以 `jax-fem` 为基架/参考，分阶段复现 Jia 与 Zhang 的有限应变多材料弹塑性拓扑优化论文的核心 optimization pipeline 与代表性 2D 结果。
- 本项目希望交付的最终成果是：
  - 一个可运行、可审计的 JAX 实现，用于有限应变弹塑性前向分析与后续优化；
  - 一组与论文附录验证口径对齐的最小验证案例，至少覆盖等容塑性流动和路径相关状态更新；
  - 一个边界清晰的复现结论，说明哪些论文能力已复现、哪些尚未进入当前预算；
  - 一个代表性主算例的优化复现结果，当前固定为 `2D damper`。
- 本项目中 AI 的角色是：辅助起草文档、搭建配置、实现代码、执行最小验证并整理证据；milestone 切换、预算扩张和论文级科学结论由人工确认。

## 科学问题与项目起点
### 科学问题
- 当前项目的核心 scientific question 1：能否在 JAX 中稳定实现论文所需的有限应变弹塑性状态更新，并保持等容塑性流动约束？
- 当前项目的核心 scientific question 2：能否在路径相关前向分析之上构建与论文目标一致的梯度/敏感度工作流，而不依赖 FEniCSx 原实现？
- 当前项目的核心 scientific question 3：在当前预算内，能否先在 2D damper 场景上得到与论文主结论一致的定性或半定量结果？

### 项目起点
- 当前已经具备的代码、数据、文档或实验基础是什么？
  - 论文原文 PDF、抽取后的 `full.md`、图像与结构化解析文件已保存在 `data/` 下；
  - 外部 JAX 参考仓库 `jax-fem` 的本地只读 checkout 可作为基架；
  - conda 环境 `jax_grad_top_v1` 已存在并包含 JAX，但尚未补齐 `jax-fem` 所需的若干依赖。
- 当前主线要推进的内容：先固定边界和 Claude Code 配置，再完成有限应变弹塑性前向验证所需的最小 JAX scaffold。

## 物理、数据或数值假设
- 研究对象：论文中的多材料有限应变弹塑性拓扑优化框架，优先关注 2D 结构和 damper 类问题。
- 分析设定：本项目使用 JAX 实现；`jax-fem` 仅作为 mesh/problem/solver/AD 风格参考，不视为论文目标算法本身。
- 关键边界条件或数据前提：
  - 当前优先使用 `jax_grad_top_v1`，不默认新建环境；
  - 只在当前 milestone 需要时阅读论文相关章节，不默认整篇精读；
  - 先做 2D、小规模、最小可验证问题，再决定是否扩展到 3D 或多阶段工况。
- 关键输入输出定义：
  - 输入：论文方法定义、`data/.../full.md` 中相关章节、`jax-fem` 参考 API、后续写入 `configs/cases/` 的案例配置；
  - 输出：JAX 实现代码、最小验证结果、阶段性复现结论与配置快照。
- 必须固定不变的比较前提：论文的数学对象、验证口径和主动冻结的 milestone 边界必须保持一致；不把 FEniCSx 的并行性能当作当前 JAX 复现的验收标准。

## 规范化算例边界
- `Case A`: 材料点/局部状态更新验证
  - 目的：验证有限应变弹塑性更新、等容塑性流动、路径相关内部变量。
  - 典型形式：单轴拉伸、单轴循环加载、附录风格最小应力应变路径。
- `Case B`: 小规模 2D forward 验证
  - 目的：把 `Case A` 的本构更新嵌入最小 2D 前向有限元闭环。
  - 典型形式：小网格、小载荷步、小 history update 闭环。
- `Case C`: 主优化复现算例
  - 目的：完成论文核心 optimization pipeline 的代表性复现。
  - 当前固定主算例：`2D damper`。
- 明确排除：
  - `3D bumper`
  - `profiled sheet`
  - 全论文所有参数组合、权重扫描、成本/质量/CO2 扫描
  - 论文全部图表的逐项逐像素复刻

## 主要指标与验收口径
- 科学目标指标：能否形成“有限应变弹塑性前向分析 -> 最小验证 -> 2D 代表性优化”的闭环。
- 数值、实验或系统验证指标：
  - 材料点或单元级状态更新满足等容塑性流动，并通过 Appendix D 风格的最小验证；
  - 前向求解在增量加载下可稳定收敛，并能正确维护历史变量；
  - 若进入优化阶段，2D damper 的目标值或力学机制应与论文主结论保持一致方向。
- 主输出量：位移、应力、内部变量、目标函数值、约束值、以及与论文验证口径对应的误差度量。
- 报告量：当前 milestone 的配置、假设、验证状态、失败根因与下一步建议。
- 验收判定方式：
  - 以 `research/Plan.md` 当前里程碑的退出条件为准；
  - 任何“已复现论文”类表述必须附带具体覆盖范围与未覆盖部分。

## 项目完成边界
- 本项目中的“完成整个 optimization reproduce 过程”固定定义为：
  - 完成 `Case A` 的材料点级验证；
  - 完成 `Case B` 的最小 2D forward 闭环；
  - 完成优化所需的 sensitivity / gradient pipeline 基本验证；
  - 完成 `Case C = 2D damper` 的代表性优化复现；
  - 明确写出未覆盖项与偏差来源。
- 本项目中的“完成”不包括：
  - `3D bumper`
  - `profiled sheet`
  - 全部多目标、多约束、多材料组合的论文级全量扫描
  - FEniCSx/FEniTop 原实现的工程级等价复刻

## 里程碑定义
- Milestone 1：范围冻结与 JAX 基架搭建
  - 覆盖：真实研究文档、Claude Code 项目配置、环境策略、`jax-fem` 只读接入方式、最小验证入口定义。
  - 目标：把模板项目收敛成一个边界清晰、可安全推进的复现仓库。
- Milestone 2：有限应变弹塑性前向与敏感度验证
  - 覆盖：`Case A` 与 `Case B`，即有限应变状态更新、等容塑性流动验证、历史变量维护、Appendix D/F 风格最小验证、小规模 2D forward。
  - 目标：建立不依赖 FEniCSx 原实现的 JAX 前向/敏感度核心闭环。
- Milestone 3：2D damper 代表性复现
  - 覆盖：`Case C = 2D damper` 场景、目标函数闭环、必要的材料分布与机制解释。
  - 目标：在受控预算内复现论文的代表性 2D optimization 结果与关键机制。
- 当前激活 milestone 以 `research/Plan.md` 为准；本文件只定义长期含义。

## 阶段决策原则
- 如果变化影响长期科研定义、成功标准、milestone 含义或测试集政策，应先修改本文件，再同步 `research/Plan.md`。
- 如果变化只影响当前阶段任务拆分、执行顺序或退出条件，则只修改 `research/Plan.md`。
- 每次有意义变化尽量只改变一个主要因素，以保证结论可解释。

## 职责边界
- `configs/`: 实验、训练、运行或数值配置
- `research/`: 科研定义、当前计划、执行规则和历史记录
- `engineering/`: 当前代码执行计划与实现范围
- `src/`: 算法、模型、系统、服务或分析器实现
- `results/` / `result/`: 实验输出、对比结果和阶段产物

## AI 协作规则
- AI 可以参与文档起草、配置编辑、代码实现、结果汇总和流程执行。
- AI 不得在未记录的情况下改变 milestone 规则、验收口径或测试集政策。
- milestone 切换、论文级结论和科学解释最终由人确认。

## 硬约束
- Never modify protected raw inputs.
- Treat the external `jax-fem` repository as read-only unless explicitly instructed otherwise.
- Prefer config edits over hardcoded changes.
- Do not tune against the protected evaluation set.
- Do not overwrite best-known results unless explicitly instructed.

## 搜索预算
- 当前项目的搜索预算定义为：在 Milestone 3 完成前，不进入 3D bumper、profiled sheet、多阶段 metal-forming、成本/质量/CO2 约束扫描，也不进行大规模参数扫掠；优先把预算消耗在 `Case A -> Case B -> Case C` 这条单主线闭环上。

## 交付物
- 可复现实验配置：`configs/cases/` 中至少有一套与当前 milestone 对齐的稳定配置说明。
- 可运行验证入口：每个 milestone 至少有一个最小命令或脚本入口可复查当前状态。
- 关键结果或失败结论：明确说明当前复现了什么、没复现什么，以及主要阻塞点。
- 更新后的 `research/Plan.md` 与 `research/Log.md`：保持与当前激活里程碑一致。

## 完成条件
- 目标结果达到并可复现；或
- 在当前预算耗尽后，形成清晰的阶段性否定结论与后续建议。
