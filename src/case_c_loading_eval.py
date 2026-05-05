"""
Case C — loading evaluation workflow.

Loads an optimized design and evaluates its elastoplastic response under
multiple loading schedules, producing force-displacement and energy-
displacement curves comparable to paper Fig. 4/5/6.

Schedules run:
  1. Smoke (3-step half-cycle)      — for cross-check with optimization
  2. Reduced 16-step half-cycle     — first scale-up
  3. 32-step half-cycle (power)     — paper-aligned optimization schedule
  4. 44-step full cycle (sin)       — paper-aligned evaluation schedule
  5. Increasing amplitudes (3 cyc)  — Fig. 5 style
  6. Multi-cycle (3 cycles, ~60-80 steps) — Fig. 6 style (reduced)

Usage:
  PYTHONPATH=src conda run -n jax_grad_top_v1 python src/case_c_loading_eval.py

  Optional args:
    --npz PATH        Path to optimization_results.npz (default: results/case_c/)
    --mesh Nx Ny      Mesh dimensions (default: 20 4)
    --out DIR         Output directory (default: results/case_c/)
    --smoke-only      Only run the smoke schedule (fast)
    --schedules S     Comma-separated list: smoke,16hc,32hc,44fc,inc,multi

Output (saved to results/case_c/loading_evaluation_{mesh_label}_{schedule}.npz):
  Per schedule: scales, J_energy, forces (N_step+1,), displacements,
  cumulative_energies, alpha_max, gamma_max, plus solid-only diagnostics
  (alpha_max_solid, alpha_mean_solid, gamma_max_solid, rho_weighted_alpha_mean).
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from jax_fem.problem import Problem
from jax_fem.solver import solver
from jax_fem.utils import save_sol
from jax_fem.generate_mesh import rectangle_mesh, Mesh
from jax_fem.mma import MMA

from constitutive import (return_mapping_step, embed_2d_to_3d, extract_2d_pk1,
                          dev)
from multi_material import (compute_physical_design, interpolate_all_properties,
                            DEFAULT_MATERIALS, STEEL, BRONZE,
                            heaviside_projection, d_heaviside_d_zeta)
from loading import (SCALES_SMOKE,
                     make_half_cycle_loading, make_full_cycle_loading,
                     make_multi_cycle_loading,
                     make_increasing_amplitude_loading)

# Reuse helpers from case_c_2d_damper
from case_c_2d_damper import (MultiMaterialPlasticity, _make_initial_state,
                              forward_damper, compute_damper_energy,
                              pk1_stabilized_from_state, compute_phi_arr,
                              build_density_filter_matrix,
                              linear_elastic_stress_2d_np,
                              _pk1_stab_jax)


# ===========================================================================
# Reaction force computation
# ===========================================================================

def assemble_internal_force(states, step_idx, problem):
    """Assemble global internal force vector at the converged state.

    Uses stored internal variables and the void-stabilized PK1 stress,
    consistent with the forward solve.

    Returns
    -------
    f_int : ndarray, shape (n_dofs,)
    """
    fe = problem.fe
    n_dofs = fe.num_total_nodes * fe.vec
    n_elem = len(fe.cells)
    nq = fe.num_quads
    v_g_JxW = np.array(fe.v_grads_JxW)
    cell_nodes = np.array(fe.cells)
    phi_arr = getattr(problem, 'phi_arr', None)

    st = states[step_idx]
    st_prev = None if step_idx == 0 else states[step_idx - 1]

    f_int = np.zeros(n_dofs)

    for e in range(n_elem):
        nodes_e = cell_nodes[e]
        for q in range(nq):
            ug_q = st['ug'][e, q]
            be_q = st['be'][e, q]
            beta_q = st['beta'][e, q]
            al_q = st['al'][e, q]
            Fp_q = (np.eye(3) if step_idx == 0
                    else st_prev['Fc'][e, q])
            F_curr_2d = ug_q + np.eye(2)

            mu_q = float(problem.mu_arr[e, q])
            kappa_q = float(problem.kappa_arr[e, q])
            sigma_y_q = float(problem.sigma_y_arr[e, q])
            K_q = float(problem.K_arr[e, q])
            h_q = float(problem.h_arr[e, q])
            phi_q = float(phi_arr[e, q]) if phi_arr is not None else 1.0

            P_2d = pk1_stabilized_from_state(
                be_q, beta_q, al_q, Fp_q, F_curr_2d,
                mu_q, kappa_q, sigma_y_q, K_q, h_q, phi_q)

            for j_local, node in enumerate(nodes_e):
                for d in range(2):
                    dof = node * 2 + d
                    f_int[dof] += float(
                        np.sum(P_2d[d, :] * v_g_JxW[e, q, j_local, 0, :]))

    return f_int


def get_top_edge_dofs(problem, ly, component=0):
    """Get DOF indices for the top edge (y=ly), in the specified component.

    Parameters
    ----------
    problem : MultiMaterialPlasticity
    ly : float
        Y-coordinate of the top edge.
    component : int
        0 for x-dof, 1 for y-dof.

    Returns
    -------
    dofs : list of int
        DOF indices for top-edge nodes, specified component.
    """
    pts = np.array(problem.fe.points)
    top_nodes = np.where(np.isclose(pts[:, 1], ly))[0]
    return [int(node * 2 + component) for node in top_nodes]


def compute_reaction_force_curve(states, problem, scales, ly):
    """Compute reaction force at the loaded (top) edge for each load step.

    For the damper problem, the top edge is prescribed x-displacement (shear).
    The reaction force is the sum of x-direction internal forces at top-edge
    nodes — this is the shear force that produces the force-displacement
    hysteresis loop (paper Fig. 4(f), 5(b), 6(b)).

    Returns
    -------
    forces : ndarray, shape (n_steps+1,)
        Reaction force at steps 0..N (step 0 = zero).
    displacements : ndarray, shape (n_steps+1,)
        Applied displacement at steps 0..N (step 0 = 0.0).
    """
    top_dofs_x = get_top_edge_dofs(problem, ly, component=0)
    n_steps = len(states)

    forces = np.zeros(n_steps + 1)
    displacements = np.zeros(n_steps + 1)

    for n in range(n_steps):
        f_int = assemble_internal_force(states, n, problem)
        forces[n + 1] = sum(f_int[dof] for dof in top_dofs_x)
        displacements[n + 1] = scales[n]

    return forces, displacements


def compute_cumulative_energy_curve(states, problem, scales):
    """Compute cumulative (step-by-step) hysteretic energy.

    Returns  (n_steps+1,) arrays where index 0 = 0.
    Cumulative energy at step k = sum_{n=1..k} 0.5*(P_n+P_{n-1}):(u_n-u_{n-1})*w
    """
    n_steps = len(scales)
    n_elem = len(problem.fe.cells)
    nq = problem.fe.num_quads
    fe = problem.fe
    phi_arr = getattr(problem, 'phi_arr', None)

    step_energies = np.zeros(n_steps)

    for n in range(n_steps):
        st = states[n]
        for c in range(n_elem):
            u_g = st['ug'][c]
            u_g_prev = (np.zeros_like(u_g) if n == 0
                        else states[n - 1]['ug'][c])
            du = u_g - u_g_prev

            for q in range(u_g.shape[0]):
                F_curr_2d = u_g[q] + np.eye(2)

                mu_q = float(problem.mu_arr[c, q])
                kappa_q = float(problem.kappa_arr[c, q])
                sigma_y_q = float(problem.sigma_y_arr[c, q])
                K_q = float(problem.K_arr[c, q])
                h_q = float(problem.h_arr[c, q])
                phi_q = float(phi_arr[c, q]) if phi_arr is not None else 1.0

                Pn_2d = pk1_stabilized_from_state(
                    st['be'][c, q], st['beta'][c, q],
                    st['al'][c, q], st['Fc'][c, q], F_curr_2d,
                    mu_q, kappa_q, sigma_y_q, K_q, h_q, phi_q)

                if n == 0:
                    Pnm_2d = np.zeros((2, 2))
                else:
                    st_p = states[n - 1]
                    F_prev_2d = st_p['ug'][c, q] + np.eye(2)
                    Pnm_2d = pk1_stabilized_from_state(
                        st_p['be'][c, q], st_p['beta'][c, q],
                        st_p['al'][c, q], st_p['Fc'][c, q], F_prev_2d,
                        mu_q, kappa_q, sigma_y_q, K_q, h_q, phi_q)

                JxW_q = float(fe.JxW[c, q])
                step_energies[n] += 0.5 * float(
                    np.sum((Pn_2d + Pnm_2d) * du)) * JxW_q

    cumulative = np.concatenate([[0.0], np.cumsum(step_energies)])
    displacements = np.concatenate([[0.0], np.asarray(scales)])
    return cumulative, displacements


# ===========================================================================
# Schedule definitions
# ===========================================================================

SCHEDULE_SMOKE = {
    'key': 'smoke',
    'desc': '3-step half-cycle (reduced / smoke)',
    'scales': SCALES_SMOKE,
}

SCHEDULE_16HC = {
    'key': '16hc',
    'desc': '16-step half-cycle, power schedule',
    'scales': make_half_cycle_loading(16, 0.24, 'power'),
}

SCHEDULE_32HC = {
    'key': '32hc',
    'desc': '32-step half-cycle, power schedule (paper-aligned opt)',
    'scales': make_half_cycle_loading(32, 0.24, 'power'),
}

SCHEDULE_44FC = {
    'key': '44fc',
    'desc': '44-step full cycle, sin schedule (paper-aligned eval)',
    'scales': make_full_cycle_loading(44, 0.24, 'sin'),
}

SCHEDULE_INC = {
    'key': 'inc',
    'desc': 'Increasing amplitudes [0.10, 0.20, 0.30], 16 steps/cycle, sin',
    'scales': None,  # computed in evaluate_design
    'make_fn': lambda: make_increasing_amplitude_loading(
        [0.10, 0.20, 0.30], steps_per_cycle=16, half_cycle_eval=False,
        schedule='sin'),
}

SCHEDULE_MULTI = {
    'key': 'multi',
    'desc': 'Multi-cycle [0.10, 0.20, 0.30], 20 steps/cycle, sin',
    'scales': None,
    'make_fn': lambda: make_multi_cycle_loading(
        [0.10, 0.20, 0.30], steps_per_cycle=20, schedule='sin'),
}

ALL_SCHEDULES = [SCHEDULE_SMOKE, SCHEDULE_16HC, SCHEDULE_32HC,
                 SCHEDULE_44FC, SCHEDULE_INC, SCHEDULE_MULTI]


# ===========================================================================
# Problem builder for evaluation
# ===========================================================================

def build_eval_problem(mesh, rho_bar, xi_bar, materials, p_xi,
                       scales, H, Hs):
    """Build MultiMaterialPlasticity problem for a given design and loading.

    Parameters
    ----------
    mesh : Mesh
    rho_bar, xi_bar : ndarray
        Physical (filtered + projected) design variables.
    materials : list of dict
    p_xi : float
        Material penalty parameter.
    scales : list of float
        Loading schedule — first scale used for initial BC setup.
    H, Hs : sparse array or None
        Density filter matrices.

    Returns
    -------
    problem : MultiMaterialPlasticity
    """
    props = interpolate_all_properties(materials, rho_bar, xi_bar,
                                       p_xi=p_xi)

    bottom = lambda pt: jnp.isclose(pt[1], 0.0)
    top_fn = lambda pt: jnp.isclose(pt[1], 1.0)
    zero = lambda pt: 0.0
    def td_fn(s):
        return lambda pt: s * 1.0

    bc_info = [[bottom, bottom, top_fn],
               [0, 1, 0],
               [zero, zero, td_fn(scales[0])]]

    problem = MultiMaterialPlasticity(
        mesh, rho_bar, xi_bar, props, scales=scales,
        dirichlet_bc_info=bc_info)
    return problem


# ===========================================================================
# Evaluation driver
# ===========================================================================

def evaluate_schedule(problem, scales, schedule_key, rho_bar=None):
    """Run forward evaluation for a single loading schedule.

    Returns dict with full curve data.
    """
    print(f"    Forward solve ({len(scales)} steps)...", flush=True)
    states = forward_damper(problem, scales)

    print(f"    Computing J_energy...", flush=True)
    J = compute_damper_energy(states, problem)

    print(f"    Computing force-displacement curve...", flush=True)
    ly = 1.0  # mesh top y-coordinate
    forces, displacements = compute_reaction_force_curve(
        states, problem, scales, ly)

    print(f"    Computing cumulative energy curve...", flush=True)
    cum_energies, en_displacements = compute_cumulative_energy_curve(
        states, problem, scales)

    # Per-element max alpha and gamma
    alpha_per_elem = np.max(states[-1]['al'], axis=1)
    gamma_per_elem = np.max(states[-1]['gam'], axis=1)
    alpha_max_all = float(np.max(alpha_per_elem))
    gamma_max_all = float(np.max(gamma_per_elem))

    # Solid-only diagnostics
    if rho_bar is not None:
        solid_mask = rho_bar > 0.1
        if np.any(solid_mask):
            alpha_max_solid = float(np.max(alpha_per_elem[solid_mask]))
            alpha_mean_solid = float(np.mean(alpha_per_elem[solid_mask]))
            gamma_max_solid = float(np.max(gamma_per_elem[solid_mask]))
        else:
            alpha_max_solid = 0.0
            alpha_mean_solid = 0.0
            gamma_max_solid = 0.0
        rho_weighted_alpha = float(
            np.sum(rho_bar * alpha_per_elem) / np.sum(rho_bar))
    else:
        alpha_max_solid = float(alpha_max_all)
        alpha_mean_solid = float(np.mean(alpha_per_elem))
        gamma_max_solid = float(gamma_max_all)
        rho_weighted_alpha = float(np.mean(alpha_per_elem))

    result = {
        'key': schedule_key,
        'n_steps': len(scales),
        'J_energy': J,
        'scales': np.array(scales),
        'forces': forces,
        'displacements': displacements,
        'cumulative_energies': cum_energies,
        'energy_displacements': en_displacements,
        # All-element diagnostics
        'alpha_max': alpha_max_all,
        'gamma_max': gamma_max_all,
        # Solid-only diagnostics
        'alpha_max_solid': alpha_max_solid,
        'alpha_mean_solid': alpha_mean_solid,
        'gamma_max_solid': gamma_max_solid,
        'rho_weighted_alpha_mean': rho_weighted_alpha,
        # Per-element and per-step
        'alpha_per_elem': alpha_per_elem,
        'alpha_history': np.array([np.mean(s['al']) for s in states]),
        'solid_mask_count': int(np.sum(rho_bar > 0.1)) if rho_bar is not None else len(alpha_per_elem),
    }
    return result


def evaluate_design(rho_bar, xi_bar, mesh, materials, p_xi,
                    schedules, H, Hs, out_dir, mesh_label):
    """Run evaluation(s) on a fixed design.

    Parameters
    ----------
    rho_bar, xi_bar : ndarray
        Physical design variables.
    mesh : Mesh
    materials : list of dict
    p_xi : float
    schedules : list of schedule dicts
    H, Hs : density filter matrices or None
    out_dir : str
    mesh_label : str
        e.g. '20x4' for output file naming.

    Returns
    -------
    all_results : dict of {key: result_dict}
    """
    all_results = {}

    for sched in schedules:
        print(f"\n  --- Schedule: {sched['desc']} ---", flush=True)

        # Resolve scales (may be a callable for dynamic schedules)
        if sched['scales'] is not None:
            scales = sched['scales']
        elif 'make_fn' in sched:
            scales_tuple = sched['make_fn']()
            if isinstance(scales_tuple, tuple):
                scales = scales_tuple[0]
            else:
                scales = scales_tuple
        else:
            print(f"    [SKIP] No scales defined")
            continue

        print(f"    Steps: {len(scales)}", flush=True)

        # Build problem
        try:
            problem = build_eval_problem(
                mesh, rho_bar, xi_bar, materials, p_xi, scales, H, Hs)
        except Exception as e:
            print(f"    [FAIL] Problem build error: {e}", flush=True)
            continue

        # Evaluate
        try:
            result = evaluate_schedule(problem, scales, sched['key'],
                                       rho_bar=rho_bar)
            all_results[sched['key']] = result

            print(f"      J_energy = {result['J_energy']:.8e}", flush=True)
            print(f"      alpha_max = {result['alpha_max']:.4e}", flush=True)
            print(f"      gamma_max = {result['gamma_max']:.4e}", flush=True)
        except Exception as e:
            print(f"    [FAIL] Evaluation error: {e}", flush=True)
            import traceback
            traceback.print_exc()
            continue

    # Save each schedule result to a unique file
    for key, res in all_results.items():
        save_dict = {
            'mesh_label': mesh_label,
            'n_elem': len(rho_bar),
            'rho_bar': rho_bar,
            'xi_bar': xi_bar,
            'key': key,
            'J_energy': res['J_energy'],
            'n_steps': res['n_steps'],
            'scales': res['scales'],
            'forces': res['forces'],
            'displacements': res['displacements'],
            'cumulative_energies': res['cumulative_energies'],
            'energy_displacements': res['energy_displacements'],
            'alpha_max': res['alpha_max'],
            'gamma_max': res['gamma_max'],
            'alpha_max_solid': res['alpha_max_solid'],
            'alpha_mean_solid': res['alpha_mean_solid'],
            'gamma_max_solid': res['gamma_max_solid'],
            'rho_weighted_alpha_mean': res['rho_weighted_alpha_mean'],
            'alpha_per_elem': res['alpha_per_elem'],
            'alpha_history': res['alpha_history'],
            'solid_mask_count': res['solid_mask_count'],
        }

        npz_path = os.path.join(
            out_dir, f'loading_evaluation_{mesh_label}_{key}.npz')
        np.savez(npz_path, **save_dict)
        print(f"  -> Saved {npz_path}", flush=True)

    return all_results


# ===========================================================================
# CLI entry point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Case C — loading evaluation workflow')
    parser.add_argument('--npz', type=str, default=None,
                        help='Path to optimization_results.npz')
    parser.add_argument('--mesh', type=int, nargs=2, default=[20, 4],
                        help='Mesh dimensions Nx Ny')
    parser.add_argument('--out', type=str, default=None,
                        help='Output directory')
    parser.add_argument('--smoke-only', action='store_true',
                        help='Only run the smoke schedule')
    parser.add_argument('--schedules', type=str, default=None,
                        help='Comma-separated: smoke,16hc,32hc,44fc,inc,multi')
    args = parser.parse_args()

    # ---- Paths ----
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res_dir = args.out or os.path.join(proj_root, 'results', 'case_c')
    os.makedirs(res_dir, exist_ok=True)

    Nx, Ny = args.mesh
    Lx, Ly = 5.0, 1.0
    mesh_label = f'{Nx}x{Ny}'
    print(f"Case C — loading evaluation", flush=True)
    print(f"  Mesh: {Nx}x{Ny} ({Lx}x{Ly})", flush=True)

    # ---- Expected element count ----
    expected_n_elem = Nx * Ny

    # ---- Find / load optimization results ----
    if args.npz is not None:
        npz_path = args.npz
    else:
        # Try default locations
        candidates = [
            os.path.join(res_dir, 'optimization_results.npz'),
            os.path.join(res_dir, f'optimization_results_{mesh_label}.npz'),
        ]
        npz_path = None
        for c in candidates:
            if os.path.exists(c):
                npz_path = c
                break

    design_loaded = False
    if npz_path and os.path.exists(npz_path):
        print(f"  Loading design from: {npz_path}", flush=True)
        data = np.load(npz_path, allow_pickle=True)

        if 'rho_bar_final' in data:
            rho_bar = data['rho_bar_final']
            xi_bar = data['xi_bar_final']
            if len(rho_bar) == expected_n_elem:
                design_loaded = True
                p_xi = float(data.get('p_xi_final', 1.5))
            else:
                print(f"  [WARN] Design has {len(rho_bar)} elements but "
                      f"mesh has {expected_n_elem}. Using uniform design.",
                      flush=True)
        elif 'rho_final' in data:
            rho_raw = data['rho_final']
            xi_raw = data.get('xi_final',
                              np.ones((len(rho_raw), 1)) * 0.5)
            if len(rho_raw) == expected_n_elem:
                meshio_tmp = rectangle_mesh(Nx, Ny, Lx, Ly)
                mesh_tmp = Mesh(meshio_tmp.points,
                                meshio_tmp.cells_dict['quad'])
                H_tmp, Hs_tmp = build_density_filter_matrix(
                    mesh_tmp, rmin=2.0 * max(Lx/Nx, Ly/Ny))
                rho_bar, xi_bar = compute_physical_design(
                    rho_raw, xi_raw, H=H_tmp, Hs=Hs_tmp)
                design_loaded = True
                p_xi = float(data.get('p_xi_final', 1.0))

    if not design_loaded:
        print(f"  [INFO] Using uniform design rho=0.5, xi=0.5, p_xi=1.0",
              flush=True)
        rho_bar = np.ones(expected_n_elem) * 0.5
        xi_bar = np.ones((expected_n_elem, 2)) * 0.5
        xi_bar[:, 0] = 0.5  # ~equal Steel/Bronze
        xi_bar[:, 1] = 0.5
        p_xi = 1.0

    # ---- Build mesh ----
    meshio_m = rectangle_mesh(Nx, Ny, Lx, Ly)
    mesh = Mesh(meshio_m.points, meshio_m.cells_dict['quad'])
    n_elem = Nx * Ny
    print(f"  Elements: {n_elem}, nodes: {mesh.points.shape[0]}", flush=True)

    # ---- Density filter for BC ----
    # Use the same rmin as optimization
    H, Hs = build_density_filter_matrix(mesh, rmin=2.0 * max(Lx/Nx, Ly/Ny))
    print(f"  Density filter for BC: rmin={2.0*max(Lx/Nx, Ly/Ny):.3f}",
          flush=True)

    # ---- Materials (scaled, same as in case_c_2d_damper.py) ----
    test_materials = [
        {'E': 2.0, 'nu': 0.27, 'sigma_y': 0.2, 'K': 0.0, 'h': 0.5,
         'sigma_inf': 0.2, 'delta_sat': 0.0},
        {'E': 0.8, 'nu': 0.35, 'sigma_y': 0.15, 'K': 0.3, 'h': 0.0,
         'sigma_inf': 0.15, 'delta_sat': 0.0},
    ]

    # ---- Select schedules ----
    if args.smoke_only:
        schedule_list = [SCHEDULE_SMOKE]
    elif args.schedules is not None:
        keys = args.schedules.split(',')
        key_to_sched = {s['key']: s for s in ALL_SCHEDULES}
        schedule_list = [key_to_sched[k] for k in keys if k in key_to_sched]
        if not schedule_list:
            print(f"  [WARN] No valid schedules in '{args.schedules}', "
                  f"using all", flush=True)
            schedule_list = ALL_SCHEDULES
    else:
        schedule_list = ALL_SCHEDULES

    print(f"\n  Schedules to run ({len(schedule_list)}):", flush=True)
    for s in schedule_list:
        print(f"    - {s['key']}: {s['desc']}", flush=True)

    # ---- Run ----
    all_results = evaluate_design(
        rho_bar, xi_bar, mesh, test_materials, p_xi,
        schedule_list, H, Hs, res_dir, mesh_label)

    # ---- Summary ----
    print(f"\n{'='*60}", flush=True)
    print(f"Evaluation summary:", flush=True)
    print(f"{'='*60}", flush=True)
    for key, res in all_results.items():
        print(f"  {key}: J={res['J_energy']:.6e}, "
              f"α_max={res['alpha_max']:.4e}, "
              f"α_max_solid={res['alpha_max_solid']:.4e}, "
              f"α_mean_solid={res['alpha_mean_solid']:.4e}, "
              f"γ_max_solid={res['gamma_max_solid']:.4e}, "
              f"ρw_α={res['rho_weighted_alpha_mean']:.4e}, "
              f"F_max={np.max(np.abs(res['forces'])):.4e}", flush=True)

    print(f"\nDone. Results in {res_dir}/", flush=True)
    return all_results


if __name__ == '__main__':
    main()
