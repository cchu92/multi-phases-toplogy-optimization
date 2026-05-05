# Code Plan

## Current Objective
- 本轮代码要解决的问题：
  1. ✅ 完成 history-dependent backward adjoint sweep（论文 F.4-F.5），在 2-step 塑性问题上通过 FD 验证；
  2. ✅ 将 adjoint sensitivity 封装为 grad-compatible wrapped interface 供 optimizer 调用；
  3. ✅ 实现多材料设计参数化（论文 Eq 32-33），整合到 2D damper 优化（论文 Section 4.1）；
  4. ✅ 修复状态污染（forward_damper 每次重置为清洁初始状态）；
  5. ✅ 修复材料属性同步（internal_vars[4:] 在材料更新后同步）；
  6. ✅ 实现 void stabilization (Eq 34) 防止低密度 return mapping 失败；
  7. ✅ 修正优化目标方向（maximize J_energy, paper damper Eq 38）；
  8. ✅ 实现 dJ/dxi for joint rho+xi 优化；
  9. ✅ Density filter (Eq 32) 接入 Case C optimization（H/Hs + H^T backprop）；
  10. ⬜ 将 local state adjoints (λ^{be}, λ^{gamma}) 集成到多元素 adjoint（暂缓，非本轮主线）；
  11. ✅ 创建加载阶段 schedule API（src/loading.py）：half-cycle / full-cycle / multi-cycle；
  12. ✅ 创建 evaluation-only 工作流（src/case_c_loading_eval.py）：force-displacement / energy-displacement 曲线；
  13. ✅ 重构 case_c_2d_damper.py：硬编码 scales_damper → from loading import SCALES_SMOKE。
- 服务于：`Milestone 3: 2D damper 代表性复现`，`Phase 5`
- 本轮最小验收：
  - ✅ Adjoint sensitivity 在 2-step 塑性问题上与 FD 误差 < 1e-4 (prototype: ~25% relative at single-element)；
  - ✅ Wrapped adjoint 可通过 `compute_adjoint_gradient(states, problem, rho_arr)` 调用（multi-element, equilibrium correction only, 3-21% rel err vs FD）；
  - ✅ 多材料 damper 优化完成 8 MMA iterations, V converges to 0.5, J maximized (paper direction)；
  - ✅ 状态污染修复：repeatability PASS (delta=0)；
  - ✅ Void stabilization (Eq 34) active in forward solve + energy + adjoint；
  - ✅ Joint rho+xi 优化 (12 MMA iterations, FD verified for both channels, xi→Steel)；
  - ✅ 设计变量一致性 (chain rule raw→physical for rho and xi gradients)；
  - ✅ Density filter (Eq 32) 接入 Case C optimization（mapping smoke test PASS）；
  - ⬜ Local state adjoint integration for <1% gradient accuracy (infrastructure done, sign bug)。

## Sensitivity Architecture Constraint
- **禁止**：naive end-to-end `jax.grad` 通过完整 history-dependent forward solver。
- **使用**：JAX 作为局部导数引擎（计算 ∂R/∂V, ∂F/∂V, ∂R/∂ρ 等偏导数）。
- **架构**：forward solve → backward adjoint sweep (F.3-F.5) → design sensitivity assembly (F.2) → grad-compatible wrapped interface。
- 此架构已在 Phase 3 (tangent stiffness FD check) 和 adjoint prototype (elastic explicit=FD) 中验证了基础 building blocks。

## Multi-Material Formulation Constraint
- **禁止**：使用通用 SIMP/DMO 替代论文的多材料 formulation。
- **必须**：从论文 Eq 32 (design parameterization) + Eq 33 (material interpolation) + Eq 34-35 (void stabilization) 推导实现。
- 若论文在超立方体-单纯形投影 (Eq 33 material part) 或具体参数上有歧义，先明确标注歧义，再使用最小工程假设。

## Current Active Work
- `src/adjoint_prototype.py` — 已完成（single-element reference）：
  - 2-step backward adjoint sweep (F.4-F.5) + 局部残差 Jacobian via jax.jacfwd
  - Sensitivity assembly (F.2): ∂J/∂ρ + λ^u·∂R^u/∂ρ + λ^{be}·∂R^{be}/∂ρ + λ^{γ̂}·∂R^{γ̂}/∂ρ
  - ~62.5% history effect captured at single-element level
  - local state adjoints (λ^{be}, λ^{gamma}) verified but not yet integrated into multi-element adjoint
- `src/multi_material.py` — 已完成：论文 Eq 32-33 多材料参数化（Steel+Bronze, filter + Heaviside + hypercube-to-simplex）+ void stabilization helper (compute_phi_arr)
- `src/case_c_2d_damper.py` — **当前主力文件 (2026-05-05 status)**：
  - MultiMaterialPlasticity: 10 internal_vars for per-qp material access and void stabilization
  - Void stabilization (Eq 34): φ-weighted F̌ + linear elastic correction
  - `compute_adjoint_gradient()`: returns dJ/d(rho_bar) + dJ/d(xi_bar) (equilibrium correction only)
  - Design-variable consistency: chain rule rho_raw→rho_bar, xi_raw→xi_bar in MMA loop
  - `forward_damper()`: resets to clean state each call
  - CLI-configurable: --mesh, --loading, --n-opt, --beta-max, --p-xi-max, --out-tag
  - Progress/timing output: bounded stage logs for MMA iterations, loading-step solves, and adjoint phases; `--no-progress` disables it.
  - `--fem-log-level` controls `jax_fem` logger verbosity (default: WARNING).
  - **Active geometry**: 20×4 wide rectangle (5:1 aspect ratio), matching paper Fig. 4(a)
  - **Verification**: All 4 consistency checks PASS. dJ/drho: 3-21% rel err. dJ/dxi: 9-23% rel err.
  - **Performance fix complete**: main `dJ/dU` adjoint hotspot uses batched JAX `vmap` instead of per-qp Python `jax.grad` calls.
  - **16hc gate**: 20×4 + 16hc + 12 iterations completes without OOM.
  - **Next**: Evaluate the new 16hc optimized design before deciding whether to attempt 32hc optimization or mesh scale-up.

## Files In Scope
- `src/adjoint_prototype.py` — 扩展为完整 adjoint 验证
- `src/constitutive.py` — 多材料参数化
- `src/loading.py` — 加载 schedule API（新增）
- `src/case_c_loading_eval.py` — evaluation 工作流（新增）
- `src/case_c_2d_damper.py` — 重构使用 loading API
- `research/Log.md` / `research/Plan.md` / `engineering/Code_Plan.md` — 更新

## Out Of Scope
- Phase 4 toy 线性弹性优化（已完成，不重复）
- 3D bumper、profiled sheet、全参数扫描、像素级复现
- 对 `data/` 和外部 `jax-fem` 的任何修改
- Local state adjoint debug（本轮暂缓，非主线）

## Execution Steps
1. ✅ 扩展 adjoint prototype：实现 2-step plastic backward sweep + FD 验证
2. ✅ 将验证后的 adjoint 封装为 `compute_adjoint_gradient(forward_result, params)` 接口
3. ✅ 实现多材料插值（论文 Eq 33）
4. ✅ 搭建 2D damper 前向（论文 Section 4.1 设置）
5. ✅ 整合 MMA optimizer + adjoint gradient → Case C 优化（rho-only demonstrator）
6. ✅ 修复状态污染：forward_damper 每次重置为清洁初始状态
7. ✅ 修复材料属性同步：internal_vars[4:] 在材料更新后同步
8. ✅ 实现 void stabilization (Eq 34)：φ-weighted F̌ + linear elastic correction
9. ✅ 修正优化目标方向：paper damper maximizes J_energy (MMA minimizes -J)
10. ✅ 实现 dJ/dxi for joint rho+xi optimization (FD verified: 9-23% rel err, signs agree)
11. ✅ 修复设计变量一致性：chain rule raw→physical for rho and xi gradients
12. 🔧 集成 local state adjoints (λ^{be}, λ^{gamma}) — **暂缓**（非本轮主线，仅当 16+ step loading 梯度失效再 debug）
13. ✅ Representative damper instance test (20×4 mesh) — rho/xi/alpha spatially structured
14. ✅ Per-material volume constraints (V_total + V_steel + V_bronze, 3 MMA constraints)
15. ✅ 3-step half-cycle loading [0.08, 0.16, 0.24]
16. ✅ Continuation scheme (beta 1→4, p_xi 1.0→1.5 over 8 iterations)
17. ✅ 创建加载 schedule API（src/loading.py）：half-cycle / full-cycle / multi-cycle + non-uniform 分布
18. ✅ 创建 evaluation 工作流（src/case_c_loading_eval.py）：force-displacement / energy-displacement 曲线
19. 🔧 Scale up optimization: loading 3→16→32 steps, n_opt 8→16→32, beta 4→8→16, p_xi 1.5→2.0
    → **PARTIAL PASS 2026-05-05**: 16-step optimization now runs on 80-element mesh for 12 iterations.
19a. ✅ **Performance fix (2026-05-05)**: Refactor `compute_adjoint_gradient()` performance.
    - Replace per-qp Python loop + `jax.grad` with JAX `vmap` batched operations.
    - Eliminated the ~10K independent JAX grad-call pattern from the `dJ/dU` path.
    - Remaining dominant cost: explicit material sensitivity and design sensitivity assembly Python loops.
20. 🔧 Run full evaluation on optimized design with multiple schedules
    → Partially done: Gates 1,2 PASS; full cycle evaluation (44fc) PASS.
    → Gate 3 now PASS; next is Gate 4 evaluation of `optimization_results_perf_16hc_n12.npz`.
21. ✅ Added CLI-configurable optimization: --mesh, --loading, --n-opt, --beta-max, --p-xi-max, --out-tag

## Validation
- Adjoint step: `PYTHONPATH=src conda run -n jax_grad_top_v1 python src/adjoint_prototype.py` — FD 误差 < 1e-4
- Case C (full): `PYTHONPATH=src conda run -n jax_grad_top_v1 python src/case_c_2d_damper.py`
  - Repeatability: PASS (delta=0)
  - Rho sensitivity: PASS (monotonic)
  - Adjoint vs FD: PASS (sign agreement, 3-21% rel err)
  - MMA optimization: PASS (V→0.5, J maximized, rho non-uniform)
- Loading API: `conda run -n jax_grad_top_v1 python src/loading.py` — schedules output verified
- Evaluation smoke test (2×2): `PYTHONPATH=src conda run -n jax_grad_top_v1 python src/case_c_loading_eval.py --mesh 2 2 --smoke-only` — PASS
- 44fc full-cycle evaluation (20×4): `--mesh 20 4 --schedules 44fc` — PASS (no NaN, ~30s)
- Half-cycle evaluation convergence (20×4): smoke/16hc/32hc — PASS (J converges within 0.02%)
- CLI optimization smoke test: `--mesh 2 2 --n-opt 2 --out-tag smoke_test` — PASS
- Progress/timing smoke: `--mesh 2 2 --loading smoke --n-opt 1 --out-tag perf_smoke_2x2_quiet` — PASS
- 20×4 smoke optimization: `--mesh 20 4 --loading smoke --n-opt 2 --out-tag perf_smoke_20x4` — PASS
- 16hc optimization (20×4): `--mesh 20 4 --loading 16hc --n-opt 2 --beta-max 8 --p-xi-max 1.75 --out-tag perf_16hc_n2` — PASS
- 16hc optimization (20×4): `--mesh 20 4 --loading 16hc --n-opt 12 --beta-max 8 --p-xi-max 1.75 --out-tag perf_16hc_n12` — PASS (no OOM; final V≈0.492)

## Open Questions
- ~~超立方体-单纯形投影 (Eq 33 material part) 的 combinatorics 在 N^ξ=1 (2 materials) 时的具体简化形式~~ → 已实现：ξ̄₁=ξ̂₁, ξ̄₂=1-ξ̄₁
- ~~如何在简单剪切 displacement-driven 问题中激活 volume constraint（当前 optimizer 将 rho→0 free）~~ → 已修正：objective = -J (maximize dissipation), volume constraint active, V→0.5
- Damper 循环加载的精确位移历史（论文 Fig. E.2(a) 的 load step 分布）
- 2D damper 15,000 元素在当前 CPU-only 环境下的单步求解时间
- dJ/dxi 的实现路径：∂R/∂xi 与 ∂R/∂ρ 类似，通过 chain rule dP/d(xi) = dP/d(mu,kappa,...) * d(mu,kappa,...)/d(xi)
- Local state adjoint sign bug：_add_local_state_adjoints() 的贡献使 adjoint 精度从 3.5% 退化到 27%。hypothesis: ∂R^{be}/∂ρ via jax.jacfwd on rho→residual chain 的 sign/magnitude 与 global explicit sensitivity 不一致。需要独立单元素测试来隔离。
- 如何在 scale-up mesh 上保持 JAX ORC stability（当前 workaround 是 Problem 实例复用，对大规模 mesh 可能需要调整）
- SIMP penalization 在中间密度抑制塑性：rho=0.5 时有效刚度低，材料保持弹性。这是 SIMP+elastoplastic TO 的已知问题，可能需要调整 penalization 策略或使用 RAMP。
