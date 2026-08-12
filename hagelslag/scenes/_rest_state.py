"""Rest-state fluid mass for a closed 2-D cavity.

A free-surface scene can be sampled at any reasonable mass: gravity compacts
the fluid until it reaches rest density and the surface absorbs the leftover
volume. That is why SPlisHSPlasH can hardcode a 0.8 volume factor. A closed,
gravity-free cavity has neither escape route -- the mass it is sampled with is
the mass it keeps, so the sampling itself has to be a rest state:

  * too little mass and every particle sits below rho0. DFSPH's density
    constraint is one-sided (it only resists compression), so the pressure
    solve never switches on and the fluid drifts apart into voids.
  * too much mass and no arrangement reaches rho0, so the solve runs to its
    iteration cap on every step without ever meeting its error target.

Two conditions fix the mass. In the bulk, a lattice at spacing d is at rest
density when V = 1 / sum_j W(r_ij). At the wall, Akinci's V_b = 1/sum_b W
over-weights the fluid-facing layer (it has no fluid in its own kernel sum),
so the first fluid column has to stand off slightly further than d for its
density to come out right. Both have to hold while the columns still span the
box exactly, which pins the volume factor to a single value.

This solves that condition on a column-reduced model: every column is an
infinite line of particles at y-spacing d, which collapses the 2-D rest state
to the column positions plus the volume factor. It ignores the corners, which
are four particles out of N^2.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares


def _cubic_kernel_2d(radius: np.ndarray, support_radius: float) -> np.ndarray:
    """SPlisHSPlasH CubicKernel2D."""
    q = np.asarray(radius, dtype=float) / support_radius
    normalization = 40.0 / (7.0 * np.pi * support_radius * support_radius)
    values = np.zeros_like(q)
    near = q <= 0.5
    far = (q > 0.5) & (q <= 1.0)
    values[near] = normalization * (6.0 * q[near] ** 3 - 6.0 * q[near] ** 2 + 1.0)
    values[far] = normalization * 2.0 * (1.0 - q[far]) ** 3
    return values


@lru_cache(maxsize=32)
def rest_state_volume_factor(
    particles_per_axis: int, wall_layers: int = 1
) -> float:
    """Volume factor giving an exact rho0 rest state in a closed unit cavity.

    Mirrors the scene's own geometry: particle diameter d = 1/(N+1), support
    radius 2d, fluid columns starting one diameter off each wall, and Akinci
    wall volumes computed from boundary samples alone.
    """
    count = int(particles_per_axis)
    diameter = 1.0 / (count + 1)
    support_radius = 2.0 * diameter
    # Offsets along a column that stay inside the support radius.
    offsets = np.arange(-2, 3) * diameter

    def line(separation: np.ndarray) -> np.ndarray:
        """Kernel contribution of a whole line of particles at y-spacing d."""
        separation = np.asarray(separation, dtype=float)
        distance = np.sqrt(separation[..., None] ** 2 + offsets**2)
        return _cubic_kernel_2d(distance, support_radius).sum(-1)

    wall = np.concatenate(
        [
            -np.arange(wall_layers) * diameter,
            1.0 + np.arange(wall_layers) * diameter,
        ]
    )
    # Akinci 2012: V_b = 1 / sum over boundary samples only.
    wall_volume = 1.0 / line(wall[:, None] - wall[None, :]).sum(1)

    def density(positions: np.ndarray, volume: float) -> np.ndarray:
        fluid = volume * line(positions[:, None] - positions[None, :]).sum(1)
        boundary = (wall_volume * line(positions[:, None] - wall[None, :])).sum(1)
        return fluid + boundary

    lattice = (np.arange(count) + 1) * diameter

    def residual(unknowns: np.ndarray) -> np.ndarray:
        return density(unknowns[:-1], unknowns[-1] * diameter * diameter) - 1.0

    # A support radius of 2d reaches two columns either side, so the position
    # block is banded; only the volume-factor column is dense. The band is
    # widened by one to stay valid while the columns shift during the solve.
    index = np.arange(count)
    sparsity = np.zeros((count, count + 1))
    sparsity[:, :count] = np.abs(index[:, None] - index[None, :]) <= 3
    sparsity[:, -1] = 1.0

    solution = least_squares(
        residual,
        np.concatenate([lattice, [1.0]]),
        jac_sparsity=sparsity,
        xtol=1.0e-14,
        ftol=1.0e-14,
    )
    if not solution.success:
        raise RuntimeError("cavity rest-state solve did not converge")
    return float(solution.x[-1])
