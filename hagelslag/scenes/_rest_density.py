"""Calibrate particle volume so the SPH density estimator returns rest density.

SPH evaluates density as a quadrature rule, rho_i = sum_j m_j W_ij. On the
lattice a scene samples, that sum is not exactly a partition of unity, so a
fluid genuinely at rest reads slightly off rho0 -- for the cubic spline at
h = 2d in 2-D the interior lattice sum is 1.000862, i.e. +0.086%, independent
of resolution.

That bias is not harmless. DFSPH constrains the *estimator*, and its tolerance
is on the mean density error (0.1% for these 2-D scenes), so a constant offset
of that size consumes most of the budget the solver has for real, local errors.
Measured at 10k in the lid-driven cavity, leaving it uncorrected doubles the
pressure iterations (37.9 against 8.7) and widens the density spread.

Choosing the particle volume so the estimator reproduces rho0 is the
zeroth-order consistency condition for the discretisation -- the same reason
quadrature weights are chosen to integrate a constant exactly. The particle
volume is a property of the discretisation, not a measured physical quantity:
SPlisHSPlasH picks 0.8*d^2 outright (FluidModel::initMasses, "mass is slightly
reduced to prevent pressure at the beginning of the simulation"), a 20%
deviation, where this is a tenth of a percent.

This needs only the density estimator, so it introduces no motion: particles
are never advanced, and the solver starts from exactly the lattice the scene
sampled. It converges in two rounds and costs a handful of neighbour searches.

Assumes a fully submerged reference state, which is what its only caller (the
lid-driven cavity) has. On a scene with a free surface the mean would be
dragged down by particles whose kernel support is truncated, and the mass
would be inflated to compensate. Restricting the mean to particles with full
support looks like the fix but is not: the neighbour count DFSPH exposes omits
boundary neighbours for a volume map by design, so that test silently drops
every near-wall particle there and calibrates against a biased population --
measured, it takes the cavity from 3.1 pressure iterations to 14.2. A
free-surface variant needs a support test that is representation-agnostic.
"""

from __future__ import annotations

import numpy as np


def calibrate_rest_density(
    simulation,
    *,
    rounds: int = 4,
    tolerance: float = 1.0e-6,
    verbose: bool = False,
) -> dict:
    """Scale particle volume until the density estimator reads rest density.

    Returns a summary of the calibrated state. The simulation is untouched
    otherwise: no particle moves, no time passes, no solver state is advanced.
    """
    volumes = np.asarray(simulation.volumes)
    if not volumes.flags.writeable:
        raise RuntimeError("simulation volume buffer is not writable")
    density0 = float(simulation.config.density0)

    scale = float("inf")
    used = 0
    for used in range(1, rounds + 1):
        simulation._simulation.refresh_densities()
        mean_density = float(np.asarray(simulation.densities).mean())
        if not np.isfinite(mean_density) or mean_density <= 0.0:
            raise RuntimeError(
                f"density estimator returned {mean_density}; cannot calibrate"
            )
        scale = density0 / mean_density
        volumes *= scale
        if abs(scale - 1.0) < tolerance:
            break
    simulation._simulation.refresh_densities()

    density = np.asarray(simulation.densities)
    diameter = float(simulation.config.particle_diameter)
    dimension = 2 if simulation.config.sim2d else 3
    summary = {
        "rounds": used,
        "density_mean": float(density.mean()),
        "density_min": float(density.min()),
        "density_max": float(density.max()),
        "volume_ratio": float(volumes.mean()) / diameter**dimension,
    }
    if verbose:
        print(
            f"rest density: {summary['rounds']} rounds  "
            f"rho={summary['density_mean']:.2f} "
            f"(min {summary['density_min']:.2f}, "
            f"max {summary['density_max']:.2f})  "
            f"V/d^{dimension}={summary['volume_ratio']:.6f}",
            flush=True,
        )
    return summary
