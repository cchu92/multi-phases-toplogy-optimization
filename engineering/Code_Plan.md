# Code Plan

## 文档用途
- 本文件是当前唯一 active 的代码执行计划。
- 它只回答“当前需要改哪些代码、按什么顺序改、如何验证、哪些实现问题尚未冻结”。
- 它不替代 `research/Spec.md`、`research/Plan.md` 或 `research/Log.md`。

## 与科研文档的边界
- `research/Spec.md`：长期稳定的科研定义与成功标准。
- `research/Plan.md`：当前 active 的 scientific plan。
- `engineering/Code_Plan.md`：当前 active 的 implementation plan。
- `research/Log.md`：历史记录。

## 使用规则
- 本文件只维护当前状态，不堆积长期历史。
- 一轮代码任务结束后，直接重写 active 内容，而不是不断追加旧任务。
- 只有当代码计划影响科研定义、milestone 含义或验收口径时，才应先回到 `research/Spec.md` 或 `research/Plan.md`。

## Current Objective
- 本轮代码要解决的问题：把“整个 optimization reproduce 过程”的工程边界、phase gate 和主算例定义冻结下来，确保后续 Claude Code 只沿一条受控主线推进。
- 它服务于哪个 scientific milestone：`Milestone 1: 范围冻结与 JAX 基架搭建`
- 本轮最小验收：
  - 文档中明确固定 `Case A / Case B / Case C`；
  - 文档中明确固定“完成整个 optimization reproduce 过程”的停止位置；
  - `CLAUDE.md` 与当前 scientific plan 不再冲突。

## Current Active Work
- 冻结主算例为 `2D damper`，冻结前置验证链路为 `Case A -> Case B -> gradient check -> Case C`。
- 使 Claude Code 的项目记忆与当前边界一致，不再把工作限制在 setup-only。
- 保留现有 `jax-fem` smoke scaffold 作为后续所有 phase 的起点验证。

## Files In Scope
- 本轮允许修改的核心文件或目录：
  - `src/`
  - `research/`
  - `engineering/`
- 本轮允许修改的配置或文档：
  - `src/README.md`
  - `research/Log.md`
- 本轮允许修改的 notebook / helper：
  - `petsc4py/`

## Out Of Scope
- 当前回合不实现论文有限应变弹塑性算法。
- `data/` 下的原始论文资产与抽取结果。
- 外部本地 `jax-fem` 参考 checkout 的任何修改。
- `3D bumper`、`profiled sheet`、全文级参数扫掠。

## Execution Steps
1. 将长期边界写入 `research/Spec.md`。
2. 将 phase gate 与当前 handoff 口径写入 `research/Plan.md`。
3. 将 Claude Code 的项目记忆与当前口径对齐。
4. 记录本轮文档冻结结果，为后续从 `Case A` 开始的实现回合做准备。

## Validation
- 最小验证命令：
  - `CLAUDE.md` 不再声明“只做 setup round，不要开始 finite-strain implementation”；
  - `research/Spec.md` / `research/Plan.md` / `engineering/Code_Plan.md` 对 `Case C = 2D damper` 的主算例边界一致。
- 完整验证方式：
  - 文档一致性人工检查；
  - 本轮如无实现变更，可不重复运行数值实验。
- 如果验证 blocked：优先记录口径冲突点，不要让 agent 在不一致文档上继续扩张实现。

## Open Questions
- 进入 `Case A` 时，应先采用论文最接近附录验证的哪条加载路径作为首个脚本？
- 当前本地 `petsc4py` 兼容层是否只保留到 finite-strain forward skeleton 阶段，还是必须先替换成真实 PETSc 包再继续？

## Handoff Note
- 新 agent 接手时阅读顺序：
  - `AGENTS.md`
  - `research/Spec.md`
  - `research/Plan.md`
  - `engineering/Code_Plan.md`
  - `research/Log.md`
- 新 agent 接手后的第一动作：
  - 先确认当前 phase gate 与主算例边界；
  - 然后从 `Case A` 开始，不得直接跳到 `2D damper` 主优化算例。
