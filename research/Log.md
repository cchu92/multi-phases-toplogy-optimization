# Log

## 记录规则
- 本文件采用追加式记录。
- 每次有意义的文档、配置、代码或实验变化后，补一条简洁记录。
- 每条记录至少说明：改了什么、为什么、验证状态如何。

## 2026-04-30
- 变更：将模板化的研究文档替换为真实项目定义；新增 `CLAUDE.md` 和 `.claude/settings.json`；把外部 `jax-fem` 仓库定义为只读参考目录。
- 原因：在正式实现有限应变弹塑性与优化前，先冻结复现边界、当前 milestone、Claude Code 权限和环境策略，避免 agent 在无边界模板仓库中自由扩张任务。
- 验证状态：文档轮验证完成；已确认 `jax_grad_top_v1` 中存在 JAX，但当前缺少 `meshio`、`petsc4py`、`gmsh` 等 `jax-fem` 常用依赖，尚未进入实现/运行阶段。

## 2026-04-30 (2)
- 变更：在 `jax_grad_top_v1` 中通过 `pip` 安装了 `pyfiglet`、`meshio`、`gmsh`、`fenics-basix`；将外部 `jax-fem` 仓库以 editable install 接入；新增 `src/jax_fem_smoke.py` 与本地 `petsc4py` 兼容层；成功生成 `results/smoke/jax_fem_poisson.vtu`。
- 原因：需要先证明当前 JAX 环境可以跑通 `jax-fem` 的最小 PDE 闭环，再继续进入论文有限应变弹塑性实现。
- 验证状态：`conda run -n jax_grad_top_v1 python -c "import jax_fem, basix, meshio, gmsh; from petsc4py import PETSc; print('ok')"` 成功；`conda run -n jax_grad_top_v1 python src/jax_fem_smoke.py` 成功。真实 `petsc4py` 安装仍 blocked：`pip install petsc4py` 因源码构建 `petsc` 时缺 `mpifort` 失败，`conda install petsc4py` 在本机 conda 22.9 求解器上过慢，因此当前 PETSc 路径依赖本地兼容层。

## 2026-04-30 (3)
- 变更：冻结了 end-to-end optimization reproduce 的项目边界；将标准主线固定为 `Case A -> Case B -> gradient check -> Case C = 2D damper`；在 `research/Spec.md`、`research/Plan.md`、`engineering/Code_Plan.md` 与 `CLAUDE.md` 中写入完成定义、phase gate 和明确排除项；新增 `research/Claude_Code_Optimization_Task.md` 作为可直接交给 Claude Code 的主任务文本。
- 原因：用户希望 Claude Code 接手整个 optimization reproduce 过程，但必须先明确“完成到哪一步为止”以及哪些论文算例和参数空间不进入当前预算。
- 验证状态：文档轮验证完成；当前口径已统一为“核心 optimization pipeline + 代表性 `2D damper` 主算例”，不包含 `3D bumper`、`profiled sheet` 和全文级参数扫描。

## 2026-04-30 (4)
- 变更：为公开 GitHub 首次上传增加 `.gitignore`，屏蔽 `data/`、生成结果、缓存与本地 Claude 设置；将项目文档中的绝对本地路径改为公开可发布的相对/描述性表述；新增 `.claude/settings.example.json` 作为本地设置模板。
- 原因：目标远端仓库 `cchu92/multi-phases-toplogy-optimization` 是 public，不能把本地绝对路径、邮箱片段和受保护原始论文资产直接推送到公开仓库。
- 验证状态：文档轮验证完成；公开仓库将不再包含本地绝对路径与 `data/` 原始资产，实际本地 `.claude/settings.json` 保持未跟踪状态。
