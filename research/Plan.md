# Plan

## 当前计划

### 当前激活的里程碑
- `Milestone 3: 2D damper 代表性复现`

### 为什么当前是这个阶段
- 已完成的前置条件：
  - Milestone 1：范围冻结 + JAX scaffold
  - Milestone 2：Case A (材料点验证) + Case B (2D forward) + Phase 3 (梯度检查)
  - Phase 4 (optimization skeleton)：线性弹性 compliance 最小化 30 步 MMA 收敛
  - Adjoint 原型：单元素 forward + 显式偏导数验证 — 弹性步 explicit=FD，塑性步确认需要完整 adjoint
- 当前必须优先推进的 gap：
  - 需要 debug 并激活 local state adjoint (λ^{be}, λ^{gamma})，将梯度误差从 ~21% 降到 <5%；
  - 需要添加 material volume constraints 以进行真正的多材料约束优化；
  - 需要在 damper mesh 上实现 full-cycle loading + continuation scheme。

### 当前状态
- 当前项目处于什么阶段：Milestone 3，Phase 5（2D damper 主优化复现）。
- 当前已经具备的入口、实现、数据或实验基础：
  - `src/constitutive.py`：有限应变弹塑性 return mapping (Algorithm 1)
  - `src/case_a_material_point.py`：材料点级验证
  - `src/case_b_2d_forward.py`：2D plane-strain 前向 FEM
  - `src/gradient_check.py`：梯度验证（材料点 AD + FEM 切线刚度 FD）
  - `src/optimization_skeleton.py`：线性弹性 MMA 优化闭环
  - `src/adjoint_prototype.py`：单元素 full backward adjoint sweep (F.4-F.5) + local state adjoints
  - `src/multi_material.py`：多材料设计参数化（Eq 32-33）+ void stabilization helper (Eq 34)
  - `src/loading.py`：加载阶段 schedule API（half-cycle / full-cycle / multi-cycle，支持 non-uniform）
  - `src/case_c_loading_eval.py`：加载阶段评估工作流（force-displacement / energy-displacement 曲线）
  - `src/case_c_2d_damper.py`：多材料 2D damper 前向 + multi-element wrapped adjoint + MMA 优化
- 当前已经验证通过：
  - 材料点级验证 (Case A)
  - 2D forward 闭环 (Case B)
  - 梯度检查 (Phase 3)
  - 线性弹性 MMA 优化 (Phase 4)
  - 单元素 2-step adjoint backward sweep ~62.5% history capture (adjoint_prototype.py)
  - 多材料前向：Steel vs Bronze 产生可测的不同 J_energy
  - 多元素 wrapped adjoint：rho FD 验证 (3-21% rel err), xi FD 验证 (9-23% rel err)
  - 状态污染修复：forward_damper 每次重置为清洁初始状态
  - 材料属性同步修复：internal_vars[4:] 在材料更新后同步
  - Void stabilization (Eq 34)：防止低密度 return mapping 失败
  - 设计变量一致性：chain rule rho_raw→rho_bar, xi_raw→xi_bar 已实现
  - Density filter (Eq 32)：Case C optimization 已接入 H/Hs（目标与约束梯度用 H^T 反传）；已做 mapping smoke test
  - dJ/dxi：已实现并通过 FD 验证
  - Joint rho+xi MMA 优化：12 iterations, 两通道均 active, xi→Steel, V→0.5
- 当前尚未达成的关键结果：
  - local state adjoints (λ^{be}, λ^{gamma}) 代码已实现但禁用（sign/magnitude bug，需独立 debug round）；
  - reduced 16-step optimization 已能在 20×4 mesh 上跑完 12 iterations，但 continuation 仅达到 beta=8, p_xi=1.75（paper: beta=512, p_xi=3.0）；
  - 32-step optimization 尚未尝试；需要先评估 16hc optimized design；
  - evaluation 工作流已就绪，已完成 2×2、20×4 multi-schedule 评估和 44fc evaluation；待对新的 16hc optimized design 做 Gate 4 评估；
  - 尚未与论文主结论进行一致性/偏差分析。

### 当前目标
- 本阶段要回答的问题：能否用 wrapped adjoint 方法为多材料有限应变弹塑性优化提供可靠的梯度，并在 2D damper 场景上复现论文的优化结果？
- 本轮主线：**loading-stage reproduction**（优先于 local state adjoint debug）。
- 当前 immediate gap（必须在完整 Case C 之前完成）：
  - ~~Debug 并激活 local state adjoint (λ^{be}, λ^{gamma})~~ — **暂缓本轮主线**，仅当 16/32-step loading 下梯度方向明显失效或 MMA 发散时才回头；
  - Scale up loading steps（从 3-step → 16-step → 32-step）；
  - Run full-cycle evaluation（已创建 evaluation workflow）；
  - Scale up continuation (more iterations, higher beta/p_xi)。
- 本阶段最小可接受交付：
  - 一个通过 FD 验证的 adjoint sensitivity 模块（equilibrium correction: PASS, 3-21% rel err）；
  - 一个多材料 2D damper 优化脚本（使用 wrapped adjoint 梯度，rho-only: PASS）；
  - Loading evaluation workflow，输出 force-displacement / energy-displacement 曲线；
  - 优化后的材料分布与论文 Fig. 5/6 定性一致（pending: mesh scale-up）。

### 当前范围内
- Wrapped adjoint sensitivity 架构（forward → backward sweep → sensitivity assembly）
- 多材料设计参数化（论文 Eq 32-33）
- 2D damper 优化（论文 Section 4.1 设置）
- JAX 作为局部导数引擎（不要求 naive end-to-end grad through full solver）

### 当前范围外
- Naive end-to-end `jax.grad` 通过完整 history-dependent solver
- 3D bumper、profiled sheet
- 全参数扫描
- 像素级复现

### 后续 phase gate
- Phase 0：setup/document freeze — **[DONE]**
- Phase 1：`Case A` 材料点级验证 — **[DONE]**
- Phase 2：`Case B` 小规模 2D forward — **[DONE]**
  - 验证通过：20/20 步收敛，塑性屈服正常，应力值与 sigma_y 一致
- Phase 3：gradient / sensitivity check — **[DONE]**
  - 材料点级：AD vs FD 误差 ~1e-12；FEM 切线刚度 A 与 FD 误差 3.07e-07
- Phase 4：optimization skeleton — **[DONE]**
  - 线性弹性 compliance 最小化 30 步 MMA 收敛，compliance 降 63.9%，体积分数 0.4996
- Phase 5：`Case C = 2D damper` — **<< ACTIVE >>**
  - done when：主算例优化跑通并给出与论文主结论的一致性/偏差分析
- 限制：
  - 未完成当前 phase，不得跳到下一个 phase；
  - 想进入 `3D bumper` 或其他论文主算例，必须等待人工批准。

### 当前阶段执行说明
- Phase 5 (Case C) 是当前激活的 phase。
- 第一步（已完成）：完成 wrapped adjoint backward sweep，在 2-step 塑性问题上验证 adjoint sensitivity 与 FD 一致。
  - adjoint_prototype.py: 单元素 full backward sweep + local state adjoints, ~62.5% history capture.
  - case_c_2d_damper.py: 多元素 wrapped adjoint (equilibrium correction only), 3-21% rel err vs FD, sign consistent.
- 第二步（已完成）：将 adjoint 封装为 grad-compatible 接口，接入 MMA optimizer。
  - compute_adjoint_gradient() in case_c_2d_damper.py works with MMA.
  - 8-iteration rho-only optimization runs: V converges to 0.5, J_energy maximized (paper-consistent direction).
- 第三步（已完成）：实现多材料 2D damper 完整优化并对比论文。
  - void stabilization (Eq 34) implemented and active.
  - dJ/dxi implemented, FD verified (9-23% rel err, signs agree).
  - Design-variable consistency fixed (chain rule raw→physical).
  - Joint rho+xi optimization works on 20×4 damper mesh.
  - Rho, xi, and alpha fields are spatially non-uniform.
  - local state adjoints (λ^{be}, λ^{gamma}) implemented but disabled (sign bug).
  - Per-material volume constraints (V_total + V_steel + V_bronze) implemented (2026-05-04).
  - Density filter (Eq 32) integrated (H/Hs + H^T backprop).
  - 3-step half-cycle loading + continuation scheme (beta 1→4, p_xi 1.0→1.5) active.
- 第四步（2026-05-04 完成）：加载阶段 API + evaluation 工作流。
  - src/loading.py: make_half_cycle_loading, make_full_cycle_loading, make_multi_cycle_loading, make_increasing_amplitude_loading.
  - 支持 uniform / power（低端聚集）/ sin（两端聚集）三种分布模式。
  - src/case_c_loading_eval.py: 独立 evaluation 工作流，加载优化后设计，运行多 schedule 评估。
  - 输出 force-displacement / energy-displacement 曲线 + J_energy + alpha/gamma summary。
  - SCALES_SMOKE 保持向后兼容。
- 第五步（2026-05-05，更新）：reduced paper-like stage Gate 1-6。
  - Gate 1 (44fc evaluation) PASS：full-cycle 完成，无 NaN。
  - Gate 2 (CLI-configurable 优化) PASS：--mesh, --loading, --n-opt, --beta-max, --p-xi-max, --out-tag all work。
  - **Gate 3 (16hc optimization) PASS after performance fix**：20×4 + 16hc + 12 iterations 完成，无 OOM；final `J=2.58e-02`, `V=0.4918`, `Vs=0.2482`, `Vb=0.2436`。
  - Gate 4 (evaluate optimized design) READY — next step, should evaluate `optimization_results_perf_16hc_n12.npz` before any 32hc optimization。
  - Gate 5 (32hc optimization) NOT RUN — still gated by Gate 4 and human decision。
  - Gate 6 (documentation) DONE — Log/Plan/Code_Plan updated。
- 下一步（**Gate 4 evaluation**）：
  - 用新的 16hc optimized design 运行 bounded evaluation，先做 smoke/16hc/32hc/44fc 中的必要子集。
  - 不要直接跑 32hc optimization、40×8、15,000 elements、500 iterations、inc/multi 或 local-state adjoint debug，除非人工确认扩大预算。

### 本阶段交付物
- 一个通过 FD 验证的 adjoint sensitivity 模块（backward sweep + assembly）；
- 一个 grad-compatible wrapped interface 供 optimizer 调用；
- 加载阶段 API（half-cycle / full-cycle / multi-cycle schedule 生成）；
- 独立 evaluation 工作流（force-displacement / energy-displacement 曲线输出）；
- 一个多材料 2D damper 优化脚本，优化结果与论文定性一致。

### 退出条件
- Adjoint sensitivity 在最小多步塑性问题上与 FD 误差 < 1e-4（partial: equilibrium correction only, 3-21% rel err）；
- 2D damper 优化可运行，material distribution 与论文 Fig. 5/6 定性一致（pending: mesh scale-up + dJ/dxi）；
- 目标函数变化方向与论文一致（corrected: objective = -J_energy, paper damper maximizes dissipation）。

### 当前阻塞
- **已解除（2026-05-05）**：16-step adjoint 在 80-element mesh 上的 OOM/超时硬阻塞。
  - 修复：`compute_adjoint_gradient()` 中最主要的 per-qp `dJ/dU` `jax.grad` loop 已改为 batched `vmap`。
  - 验证：20×4 + 16hc + 12 iterations 完成并落盘。
  - 当前限制：explicit material sensitivity 与 design sensitivity assembly 仍是 Python-loop 主耗时；这是性能限制，不是物理公式阻塞。
- 软阻塞：dJ/dxi 已实现 (FD verified)；local state adjoint 仍 disabled（sign bug，非本轮主线）。
- 已知问题：macOS LLVM ORC JIT race condition (JAX 0.7.0)，通过 Problem 实例复用绕过。

### 审核与批准机制
- AI 可以起草和修改文档、配置与实现。
- 人工负责确认 milestone 切换、验收阈值、测试集政策和科研结论。
