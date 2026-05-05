"""
Multi-material design parameterization (paper Section 3.1-3.2).

Implements:
  Eq 32: design variable filtering + Heaviside projection
  Eq 33: material property interpolation
  Eq 34-35: void stabilization (stress + tangent moduli)

For N^mat = 2 materials (N^ξ = 1 design variable ξ₁):
  - ξ̄₁ = ξ̂₁ (after hypercube-to-simplex: trivially ξ̄₁=ξ̂₁, ξ̄₂=1-ξ̄₁)
  - χ̄ = [ε_ρ + (1-ε_ρ)·ρ̄^{p_χ}] · [ξ̄₁^{p_ξ}·χ₁ + ξ̄₂^{p_ξ}·χ₂]

Material properties per Table 1:
  Material 1: Steel (kinematic hardening)  — default for damper
  Material 2: Bronze (linear isotropic hardening)
"""
import numpy as np


# ===========================================================================
# Steel (material 1) — kinematic hardening
# ===========================================================================
STEEL = {
    'E': 195.0e3,     # MPa → use scaled values for prototype
    'nu': 0.27,
    'sigma_y': 226.0,  # MPa
    'K': 0.0,           # isotropic hardening modulus (MPa)
    'h': 1339.1,        # kinematic hardening modulus (MPa)
    'sigma_inf': 226.0, # residual yield strength
    'delta_sat': 0.0,   # saturation exponent
}

# ===========================================================================
# Bronze (material 2) — linear isotropic hardening
# ===========================================================================
BRONZE = {
    'E': 80.0e3,
    'nu': 0.35,
    'sigma_y': 145.0,
    'K': 952.0,
    'h': 0.0,
    'sigma_inf': 145.0,
    'delta_sat': 0.0,
}

# ===========================================================================
# Default materials for the damper optimization
# ===========================================================================
DEFAULT_MATERIALS = [STEEL, BRONZE]


# ===========================================================================
# Design parameterization (Eq 32)
# ===========================================================================
def heaviside_projection(zeta_tilde, beta, theta):
    """
    Eq 32: Heaviside projection of filtered design variable.

    zeta_hat = [tanh(βθ) + tanh(β(ζ̃ − θ))] / [tanh(βθ) + tanh(β(1−θ))]
    """
    num = np.tanh(beta * theta) + np.tanh(beta * (zeta_tilde - theta))
    den = np.tanh(beta * theta) + np.tanh(beta * (1.0 - theta))
    return num / np.maximum(den, 1e-14)


def d_heaviside_d_zeta(zeta_tilde, beta, theta):
    """Derivative of heaviside_projection w.r.t. the filtered variable ζ̃.

    d/dζ̃ [tanh(βθ) + tanh(β(ζ̃−θ))] / [tanh(βθ) + tanh(β(1−θ))]
      = β · (1 − tanh²(β(ζ̃−θ))) / [tanh(βθ) + tanh(β(1−θ))]
    """
    den = np.tanh(beta * theta) + np.tanh(beta * (1.0 - theta))
    return beta * (1.0 - np.tanh(beta * (zeta_tilde - theta)) ** 2) / np.maximum(den, 1e-14)


def filter_design_vars(zeta, H, Hs):
    """
    Linear density filter (Eq 32 text):
    ζ̃ = H @ ζ / Hs
    where H is the filter matrix (sparse), Hs = H.sum(1)
    """
    return H @ zeta / Hs


# ===========================================================================
# Physical design variables from raw design variables
# ===========================================================================
def compute_physical_design(rho_raw, xi_raw=None, beta_rho=1.0, beta_xi=1.0,
                            theta=0.5, H=None, Hs=None):
    """
    Convert raw design variables to physical variables.

    Args:
        rho_raw: (num_elements,) raw density design variable
        xi_raw: (num_elements, N^xi) raw material design variables, or None
        beta_rho, beta_xi: Heaviside sharpness parameters
        theta: projection threshold (default 0.5)
        H, Hs: filter matrix and row sums (optional; if None, skip filtering)

    Returns:
        rho_bar: physical density variable
        xi_bar: physical material variables, shape (num_elements, N^mat)
                where N^mat = N^xi + 1 and sum over last axis = 1
    """
    # Filtering (if H provided)
    if H is not None and Hs is not None:
        rho_filt = filter_design_vars(rho_raw, H, Hs)
    else:
        rho_filt = rho_raw

    # Heaviside projection
    rho_bar = heaviside_projection(rho_filt, beta_rho, theta)

    # Material variables
    if xi_raw is not None:
        Nxi = xi_raw.shape[1] if xi_raw.ndim > 1 else 1
        Nmat = Nxi + 1
        xi_raw_2d = xi_raw.reshape(-1, Nxi)

        if H is not None and Hs is not None:
            xi_filt = np.zeros_like(xi_raw_2d)
            for i in range(Nxi):
                xi_filt[:, i] = filter_design_vars(xi_raw_2d[:, i], H, Hs)
        else:
            xi_filt = xi_raw_2d

        # Heaviside projection
        xi_hat = np.zeros_like(xi_filt)
        for i in range(Nxi):
            xi_hat[:, i] = heaviside_projection(xi_filt[:, i], beta_xi, theta)

        # Hypercube-to-simplex projection (Eq 33 material part)
        # For N^xi = 1: ξ̄₁ = ξ̂₁, ξ̄₂ = 1 − ξ̄₁
        # For N^xi = 2: more complex combinatorics (see paper)
        xi_bar = np.zeros((len(rho_raw), Nmat))
        if Nxi == 1:
            xi_bar[:, 0] = xi_hat[:, 0]
            xi_bar[:, 1] = 1.0 - xi_hat[:, 0]
        elif Nxi == 2:
            # 3 materials: full hypercube-to-simplex
            # ξ̄₁ = ξ̂₁, ξ̄₂ = ξ̂₂·(1−ξ̂₁), ξ̄₃ = (1−ξ̂₂)·(1−ξ̂₁)
            xi_bar[:, 0] = xi_hat[:, 0]
            xi_bar[:, 1] = xi_hat[:, 1] * (1.0 - xi_hat[:, 0])
            xi_bar[:, 2] = (1.0 - xi_hat[:, 1]) * (1.0 - xi_hat[:, 0])
        else:
            raise ValueError(f"N^xi = {Nxi} not implemented (would have {Nmat} materials)")
    else:
        xi_bar = np.ones((len(rho_raw), 1))

    return rho_bar, xi_bar


# ===========================================================================
# Material property interpolation (Eq 33)
# ===========================================================================
def interpolate_material_property(chi_values, rho_bar, xi_bar, p_chi=3.0, p_xi=1.0,
                                  eps_rho=1e-6):
    """
    Eq 33: χ̄ = [ε_ρ + (1−ε_ρ)·ρ̄^{p_χ}] · Σ_n ξ̄_n^{p_ξ} · χ_n

    Args:
        chi_values: (Nmat,) array of material property values
        rho_bar: (num_elements,) physical density
        xi_bar: (num_elements, Nmat) physical material fractions
        p_chi: density penalty exponent (3 for κ,μ,h; 2.5 for k)
        p_xi: material penalty exponent
        eps_rho: small number to prevent void stiffness singularity

    Returns:
        chi_bar: (num_elements,) interpolated property
    """
    # Density factor
    rho_factor = eps_rho + (1.0 - eps_rho) * rho_bar ** p_chi

    # Material factor
    if xi_bar.shape[1] == 1:
        xi_factor = 1.0
    else:
        xi_factor = np.sum(xi_bar ** p_xi * chi_values[None, :], axis=1)

    return rho_factor * xi_factor


def interpolate_all_properties(materials, rho_bar, xi_bar,
                               p_kappa=3.0, p_mu=3.0, p_h=3.0, p_k=2.5,
                               p_xi=1.0, eps_rho=1e-6):
    """
    Interpolate all material properties needed for the constitutive model.

    Returns dict with keys: mu, kappa, sigma_y, K, h, sigma_inf, delta_sat
    Each value is (num_elements,) array.
    """
    Nmat = len(materials)
    nelem = len(rho_bar)

    result = {}

    # mu: shear modulus from E, nu
    mu_values = np.array([m['E']/(2*(1+m['nu'])) for m in materials])
    result['mu'] = interpolate_material_property(
        mu_values, rho_bar, xi_bar, p_chi=p_mu, p_xi=p_xi, eps_rho=eps_rho)

    # kappa: bulk modulus from E, nu
    kappa_values = np.array([m['E']/(3*(1-2*m['nu'])) for m in materials])
    result['kappa'] = interpolate_material_property(
        kappa_values, rho_bar, xi_bar, p_chi=p_kappa, p_xi=p_xi, eps_rho=eps_rho)

    # h: kinematic hardening modulus
    h_values = np.array([m['h'] for m in materials])
    result['h'] = interpolate_material_property(
        h_values, rho_bar, xi_bar, p_chi=p_h, p_xi=p_xi, eps_rho=eps_rho)

    # sigma_y: interpolated similarly but with p_k
    sigma_y_values = np.array([m['sigma_y'] for m in materials])
    result['sigma_y'] = interpolate_material_property(
        sigma_y_values, rho_bar, xi_bar, p_chi=p_k, p_xi=p_xi, eps_rho=eps_rho)

    # K (isotropic hardening): interpolated with p_k
    K_values = np.array([m['K'] for m in materials])
    result['K'] = interpolate_material_property(
        K_values, rho_bar, xi_bar, p_chi=p_k, p_xi=p_xi, eps_rho=eps_rho)

    # sigma_inf, delta_sat: simple interpolation (no penalty needed for these)
    for prop in ['sigma_inf', 'delta_sat']:
        values = np.array([m[prop] for m in materials])
        result[prop] = interpolate_material_property(
            values, rho_bar, xi_bar, p_chi=1.0, p_xi=p_xi, eps_rho=eps_rho)

    return result


# ===========================================================================
# Void stabilization (Eq 34-35)
# ===========================================================================
def compute_phi(rho_bar, p_kappa=3.0, beta_phi=500.0, theta_phi=0.1):
    """
    Compute the void stabilization factor φ (Eq 34).

    φ = Heaviside_projection(ρ̄^{p_κ})
    """
    rho_p = rho_bar ** p_kappa
    return heaviside_projection(rho_p, beta_phi, theta_phi)


def interpolate_stress(P_elastoplastic, P_linear_elastic, phi):
    """
    Eq 34: P̌ = φ·P(F̌) − φ·σ¹(ε(F̌)) + σ¹(ε(F))

    Simplified for element-wise constant φ.

    Args:
        P_elastoplastic: first PK stress from elastoplastic model (on F̌)
        P_linear_elastic: first PK stress from linear elastic model (on F̌)
        phi: void stabilization factor per element
    """
    # For φ=1: P̌ = P_elastoplastic (solid material)
    # For φ=0: P̌ = σ¹(ε(F)) (linear elastic void)
    # This is applied per-element; exact implementation in the FE Problem
    return phi, P_elastoplastic, P_linear_elastic
