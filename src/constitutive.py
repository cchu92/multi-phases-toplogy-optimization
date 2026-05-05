"""
Shared finite-strain elastoplastic constitutive model (Algorithm 1, Appendix A).

Implements the return mapping scheme from:
  Jia & Zhang (2025), "Multimaterial topology optimization for finite strain
  elastoplasticity: Theory, methods, and applications."

All functions are pure JAX transformations, differentiable via jax.grad/jacfwd.
"""
import jax.numpy as jnp
import jax


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------
def norm_tensor(T):
    """Frobenius norm of a 3x3 tensor."""
    return jnp.sqrt(jnp.sum(T * T))


def dev(T):
    """Deviatoric projection: T - (1/3)*tr(T)*I."""
    return T - (1.0 / 3.0) * jnp.trace(T) * jnp.eye(3)


# ---------------------------------------------------------------------------
# Depressed cubic solver for I1 (Appendix A, Eq. A.6)
# ---------------------------------------------------------------------------
def compute_I1_over_3(dev_be_temp):
    """
    Given dev(b̅_e), compute t = I1/3 such that det(dev + t*I) = 1.

    Solves the depressed cubic t^3 + P*t + Q = 0 where
      P = -J2, Q = J3 - 1,
      J2 = 0.5*||dev||^2, J3 = det(dev).

    Returns t > 0 (the target I1/3).
    """
    J2 = 0.5 * jnp.sum(dev_be_temp * dev_be_temp)
    J3 = jnp.linalg.det(dev_be_temp)

    P = -J2  # ≤ 0
    Q = J3 - 1.0

    delta = -(P**3 / 27.0 + Q**2 / 4.0)

    # --- delta > 0: three real roots (trigonometric form, A.4) ---
    def trig_case(_):
        sqrt_val = jnp.sqrt(-P / 3.0)
        arg = 3.0 * Q / (2.0 * P) * jnp.sqrt(-3.0 / P)
        arg = jnp.clip(arg, -1.0, 1.0)
        theta = jnp.arccos(arg)

        r1 = 2.0 * sqrt_val * jnp.cos(theta / 3.0)
        r2 = 2.0 * sqrt_val * jnp.cos((theta - 2.0 * jnp.pi) / 3.0)
        r3 = 2.0 * sqrt_val * jnp.cos((theta - 4.0 * jnp.pi) / 3.0)

        def q_positive(_):
            roots = jnp.array([r1, r2, r3])
            sorted_roots = jnp.sort(roots)
            S1 = sorted_roots[2]
            S2 = sorted_roots[1]
            # Sylvester's criterion (A.5)
            I1_S1 = 3.0 * S1
            be_S1 = dev_be_temp + S1 * jnp.eye(3)
            cond1 = be_S1[0, 0] > 0
            cond2 = be_S1[0, 0] * be_S1[1, 1] - be_S1[0, 1] * be_S1[1, 0] > 0
            return jnp.where(cond1 & cond2, S1, S2)

        def q_nonpositive(_):
            return jnp.max(jnp.array([r1, r2, r3]))

        return jax.lax.cond(Q > 0, q_positive, q_nonpositive, None)

    # --- delta == 0 ---
    def delta_zero_case(_):
        def p_zero_case(_):
            return 1.0  # deviator is zero → b̅_e = I  → I1/3 = 1

        def p_neg_case(_):
            t1 = 3.0 * Q / P
            t2 = -3.0 * Q / (2.0 * P)
            return jnp.max(jnp.array([t1, t2]))

        return jax.lax.cond(jnp.abs(P) < 1e-14, p_zero_case, p_neg_case, None)

    # --- delta < 0: one real root (Cardano) ---
    def delta_neg_case(_):
        sqrt_neg_delta = jnp.sqrt(-delta)
        u = -Q / 2.0 + sqrt_neg_delta
        v = -Q / 2.0 - sqrt_neg_delta
        sgn_u = jnp.sign(u)
        sgn_v = jnp.sign(v)
        return sgn_u * (sgn_u * u) ** (1.0 / 3.0) + sgn_v * (sgn_v * v) ** (1.0 / 3.0)

    def delta_gt_zero(_):
        return jax.lax.cond(delta > 0, trig_case, delta_neg_case, None)

    return jax.lax.cond(jnp.abs(delta) < 1e-14, delta_zero_case, delta_gt_zero, None)


# ---------------------------------------------------------------------------
# Algorithm 1: Return mapping scheme for finite strain elastoplasticity
# ---------------------------------------------------------------------------
def return_mapping_step(be_bar_n, beta_bar_n, alpha_n, F_n, F_np1,
                        mu, kappa, sigma_y, K=0.0, h=0.0,
                        sigma_inf=None, delta_sat=None):
    """
    Execute Algorithm 1 for a single material point.

    Args:
        be_bar_n:   volume-preserving elastic left Cauchy-Green (3,3)
        beta_bar_n: volume-preserving back stress (3,3)
        alpha_n:    equivalent plastic strain (scalar)
        F_n:        deformation gradient at step n (3,3)
        F_np1:      deformation gradient at step n+1 (3,3)
        mu:         shear modulus
        kappa:      bulk modulus
        sigma_y:    initial yield strength
        K:          isotropic hardening modulus (linear)
        h:          kinematic hardening modulus
        sigma_inf:  residual yield strength (nonlinear hardening)
        delta_sat:  saturation exponent (nonlinear hardening)

    Returns:
        be_bar_np1, beta_bar_np1, alpha_np1, tau, P, info
    """
    def k_iso(alpha):
        """Isotropic hardening function."""
        base = sigma_y + K * alpha
        if sigma_inf is not None and delta_sat is not None:
            base = base + (sigma_inf - sigma_y) * (1.0 - jnp.exp(-delta_sat * alpha))
        return base

    # --- Prediction stage ---
    F_n_inv = jnp.linalg.inv(F_n)
    f = F_np1 @ F_n_inv
    J_f = jnp.linalg.det(f)
    f_bar = J_f ** (-1.0 / 3.0) * f

    be_bar_tr = f_bar @ be_bar_n @ f_bar.T
    beta_bar_tr = f_bar @ beta_bar_n @ f_bar.T
    alpha_tr = alpha_n

    s_tr = mu * dev(be_bar_tr)
    xi_tr = s_tr - dev(beta_bar_tr)
    xi_tr_norm = norm_tensor(xi_tr)
    n_tr = xi_tr / jnp.where(xi_tr_norm > 0, xi_tr_norm, 1.0)

    mu_bar_tr = (mu / 3.0) * jnp.trace(be_bar_tr)
    mu_dbar_tr = mu_bar_tr - (1.0 / 3.0) * jnp.trace(beta_bar_tr)

    f_tr = xi_tr_norm - jnp.sqrt(2.0 / 3.0) * k_iso(alpha_tr)

    # --- Correction stage ---
    def plastic_correction(_):
        denom = 2.0 * mu_dbar_tr * (1.0 + h / (3.0 * mu) + K / (3.0 * mu_dbar_tr))
        gamma_hat = f_tr / denom

        dev_be_tr = dev(be_bar_tr)
        dev_be_np1 = dev_be_tr - (2.0 * mu_dbar_tr / mu) * gamma_hat * n_tr

        I1_over_3_val = compute_I1_over_3(dev_be_np1)

        be_bar_np1 = dev_be_np1 + I1_over_3_val * jnp.eye(3)
        beta_bar_np1 = beta_bar_tr + (2.0 * h / 3.0) * (mu_dbar_tr / mu) * gamma_hat * n_tr
        alpha_np1 = alpha_tr + jnp.sqrt(2.0 / 3.0) * gamma_hat
        return be_bar_np1, beta_bar_np1, alpha_np1, gamma_hat

    def elastic_step(_):
        return be_bar_tr, beta_bar_tr, alpha_tr, 0.0

    be_bar_np1, beta_bar_np1, alpha_np1, gamma_hat = jax.lax.cond(
        f_tr > 0, plastic_correction, elastic_step, None
    )

    # --- Kirchhoff stress ---
    J = jnp.linalg.det(F_np1)
    U_prime = (kappa / 2.0) * (J - 1.0 / J)
    tau_vol = J * U_prime * jnp.eye(3)
    s = mu * dev(be_bar_np1)
    tau = tau_vol + s

    # --- First Piola-Kirchhoff stress ---
    P = tau @ jnp.linalg.inv(F_np1).T

    info = dict(f_tr=f_tr, gamma_hat=gamma_hat, xi_tr_norm=xi_tr_norm,
                mu_dbar_tr=mu_dbar_tr)

    return be_bar_np1, beta_bar_np1, alpha_np1, tau, P, info


# ---------------------------------------------------------------------------
# 2D ↔ 3D helpers for plane strain
# ---------------------------------------------------------------------------
def embed_2d_to_3d(F_2d):
    """Embed 2D deformation gradient into 3D for plane strain (F_33=1, others 0)."""
    F_3d = jnp.eye(3)
    F_3d = F_3d.at[:2, :2].set(F_2d)
    return F_3d


def extract_2d_pk1(P_3d):
    """Extract 2D first Piola-Kirchhoff stress from 3D (plane strain)."""
    return P_3d[:2, :2]
