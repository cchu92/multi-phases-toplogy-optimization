"""
Loading schedule generation for multi-phase topology optimization.

Paper Section 4.1 + Appendix E / Fig. E.2(a) reference:
  Optimization: 32 non-uniform load steps (half-cycle, 0 → u_max)
  Evaluation:    44 load steps
  Fig. 5:        complete cyclic loading, u_max = 10, 20, 30 mm
  Fig. 6:        166 non-uniform steps, 3 cycles, amplitudes 10/20/30 mm

All functions return absolute displacement amplitudes (scalars) to be
applied as prescribed BC x-displacement at each load step.

Non-uniform step distribution:
  The paper uses non-uniform steps that cluster at critical transitions
  (yield onset, loading/unloading reversal).  We provide schedule options:
    'uniform': equally spaced in displacement.
    'power':   power-law spacing — clusters at low displacement (yield onset).
               Good for half-cycle (optimization) loading.
    'sin':     sinusoidal stretching — clusters at both ends of each segment.
               Good for full-cycle and multi-cycle loading.
  These are documented as "paper-aligned approximate" — the exact step
  distribution from Fig. E.2(a) is not available as raw data.

Smoke / reduced schedules (for fast iteration):
  SCALES_SMOKE = [0.08, 0.16, 0.24] — 3-step half-cycle
  This is what the reduced optimization uses by default.
"""

import numpy as np


# ===========================================================================
# Predefined schedules
# ===========================================================================

SCALES_SMOKE = [0.08, 0.16, 0.24]
"""3-step half-cycle for reduced / smoke testing.
   Paper uses 32 steps; this is ~10× coarser for fast iteration."""


# ===========================================================================
# Internal helpers
# ===========================================================================

def _power_law_nodes(n_steps, p=0.70):
    """Power-law node positions on (0, 1] — clusters at small t.

    t_i = (i / n_steps)^p,  i = 1..n_steps
    p < 1 → more steps near 0.  p=1 → uniform.
    """
    i = np.arange(1, n_steps + 1, dtype=float)
    return (i / n_steps) ** p


def _sin_stretched_nodes(n_steps, alpha=0.35):
    """Sinusoidal stretching on [0, 1] — clusters at both ends.

    eta = xi - alpha * sin(2π xi) / (2π)
    alpha=0 → uniform.  alpha=0.35 → mild clustering at 0 and 1.
    """
    xi = np.linspace(0, 1, n_steps)
    if alpha <= 0:
        return xi
    eta = xi - alpha * np.sin(2 * np.pi * xi) / (2 * np.pi)
    return eta / eta[-1]


# ===========================================================================
# Public API
# ===========================================================================

def make_half_cycle_loading(n_steps, u_max, schedule='power'):
    """Half-cycle loading:  0 → u_max  (monotonic).

    Parameters
    ----------
    n_steps : int
        Number of load steps.
    u_max : float
        Maximum applied displacement (shear amplitude).
    schedule : str
        'uniform' — equally spaced.
        'power'   — power-law clustered at low displacement (default).
        'sin'     — sinusoidal clustering at both ends.

    Returns
    -------
    scales : ndarray, shape (n_steps,)
        Displacement amplitude at each load step.
    """
    if n_steps <= 1:
        return np.array([float(u_max)])

    if schedule == 'uniform':
        return u_max * np.linspace(1.0 / n_steps, 1.0, n_steps)

    if schedule == 'power':
        return u_max * _power_law_nodes(n_steps, p=0.70)

    if schedule == 'sin':
        nodes = _sin_stretched_nodes(n_steps, alpha=0.35)
        return u_max * nodes[1:]  # drop 0, keep (0,1]
        # if the stretch makes the first node ≈ 0, ensure positivity
        scales = u_max * nodes[1:]
        scales[0] = max(scales[0], u_max / n_steps)
        return scales

    raise ValueError(f"Unknown schedule '{schedule}'")


def make_full_cycle_loading(n_steps, u_max, schedule='sin'):
    """Full (complete) cycle:  0 → u_max → 0  (load then unload).

    Parameters
    ----------
    n_steps : int
        Total number of load steps (loading + unloading).
    u_max : float
        Peak applied displacement.
    schedule : str
        'uniform' — equally spaced in linear ramp.
        'sin'     — sinusoidal clustering at load/unload transitions (default).
        'power'   — half-cycle power-law (may undershoot steps at peak).

    Returns
    -------
    scales : ndarray, shape (n_steps,)
    """
    if n_steps <= 2:
        return np.array([u_max / 2, u_max])

    half = n_steps // 2
    # Loading half: 0 → u_max
    if schedule == 'uniform':
        load = u_max * np.linspace(1.0 / half, 1.0, half)
        unload = u_max * np.linspace(1.0 - 1.0 / (n_steps - half), 0.0,
                                     n_steps - half)
    elif schedule == 'sin':
        # Cluster at both transitions: start (yield) and peak (reversal)
        nodes = _sin_stretched_nodes(half + 1, alpha=0.35)
        load = u_max * nodes[1:]  # (0, 1]
        # For unloading, reverse and cluster at peak and end
        unload_nodes = _sin_stretched_nodes(n_steps - half + 1, alpha=0.35)
        unload = u_max * (1.0 - unload_nodes[1:-1])  # [1, 0) excluding 0
        unload = u_max * unload_nodes[1:-1][::-1]  # decreasing: u_max → near 0
        # Fill to exact length
        if len(unload) < n_steps - half:
            unload = np.append(unload, 0.0)
        unload = unload[:n_steps - half]
    elif schedule == 'power':
        load = u_max * _power_law_nodes(half, p=0.70)
        unload = u_max * _power_law_nodes(n_steps - half, p=0.70)[::-1]
    else:
        raise ValueError(f"Unknown schedule '{schedule}'")

    return np.concatenate([load, unload])


def make_multi_cycle_loading(amplitudes, steps_per_cycle=55, schedule='sin'):
    """Multi-cycle loading with increasing amplitudes.

    Each cycle:  0 → +amplitude → 0  (load then fully unload).
    Used for: Fig. 6 (166 steps, 3 cycles, 10/20/30 mm amplitudes).

    Parameters
    ----------
    amplitudes : list or ndarray
        Peak displacement for each cycle, e.g. [10, 20, 30] in mm.
    steps_per_cycle : int
        Number of load steps per cycle (default 55 → 165 for 3 cycles).
    schedule : str
        'uniform' or 'sin' (default, clusters at transitions within each cycle).

    Returns
    -------
    scales : ndarray, shape (total_steps,)
        Concatenated loading for all cycles.
    step_ranges : list of tuple
        (start, end) index range for each cycle in the returned array.
    """
    all_scales = []
    step_ranges = []
    offset = 0

    for amp in amplitudes:
        cycle = make_full_cycle_loading(steps_per_cycle, float(amp),
                                         schedule=schedule)
        all_scales.append(cycle)
        step_ranges.append((offset, offset + len(cycle)))
        offset += len(cycle)

    return np.concatenate(all_scales), step_ranges


def make_increasing_amplitude_loading(amplitudes, steps_per_cycle=55,
                                       half_cycle_eval=False,
                                       schedule='sin'):
    """Loading schedule for increasing-amplitude evaluation (Fig. 5).

    Parameters
    ----------
    amplitudes : list
        Displacement amplitudes, e.g. [10, 20, 30] in mm.
    steps_per_cycle : int
        Steps per amplitude level (half-cycle) or per full cycle.
    half_cycle_eval : bool
        If True, each amplitude is a half-cycle (0 → amp).
        If False, each amplitude is a full cycle (0 → amp → 0).
    schedule : str
        Step distribution within each segment.

    Returns
    -------
    scales : ndarray
    segment_ranges : list of tuple (start, end)
        Index range for each amplitude segment.
    """
    all_scales = []
    seg_ranges = []
    offset = 0

    for amp in amplitudes:
        if half_cycle_eval:
            seg = make_half_cycle_loading(steps_per_cycle, float(amp),
                                           schedule=schedule)
        else:
            seg = make_full_cycle_loading(steps_per_cycle, float(amp),
                                           schedule=schedule)
        all_scales.append(seg)
        seg_ranges.append((offset, offset + len(seg)))
        offset += len(seg)

    return np.concatenate(all_scales), seg_ranges


# ===========================================================================
# Quick self-test
# ===========================================================================
def _demo():
    """Print representative schedules for documentation."""
    np.set_printoptions(precision=4, suppress=True)
    print("=== Loading Schedule Demo ===\n")

    print("1) Smoke (3-step half-cycle):")
    print(f"   {SCALES_SMOKE}")

    print("\n2) 8-step half-cycle (power schedule):")
    s = make_half_cycle_loading(8, 0.24, 'power')
    print(f"   {s}")

    print("\n3) 16-step half-cycle (power schedule):")
    s = make_half_cycle_loading(16, 0.24, 'power')
    print(f"   {s}")

    print("\n4) 32-step half-cycle (power schedule, paper opt):")
    s = make_half_cycle_loading(32, 0.24, 'power')
    print(f"   {s}")

    print("\n5) 44-step full cycle (sin schedule, paper eval):")
    s = make_full_cycle_loading(44, 0.24, 'sin')
    print(f"   {s}")

    print("\n6) 20-step full cycle (sin schedule):")
    s = make_full_cycle_loading(20, 0.24, 'sin')
    print(f"   shape={s.shape}")

    print("\n7) Multi-cycle (3 cycles, 20 steps/cycle, sin):")
    s, ranges = make_multi_cycle_loading([0.10, 0.20, 0.30],
                                          steps_per_cycle=20, schedule='sin')
    print(f"   total steps={len(s)}, ranges={ranges}")
    print(f"   {s}")

    print("\n8) Increasing amplitudes (3 levels, 16 steps/cycle, sin):")
    s, ranges = make_increasing_amplitude_loading([0.10, 0.20, 0.30],
                                                   steps_per_cycle=16,
                                                   half_cycle_eval=False)
    print(f"   total steps={len(s)}, ranges={ranges}")
    print(f"   {s}")


if __name__ == '__main__':
    _demo()
