from __future__ import annotations

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from ..search.jax_neighbors import create_neighbor_search
from ..search.jax_utils import (
    build_cell_table,
    build_fluid_pair_candidates_for_particles,
    lattice_cell_capacity,
    safe_candidate_indices,
)
from ..solvers.kernels import cubic_kernel_value


def compute_boundary_sample_volumes(config: DamBreakConfig, sample_positions: jax.Array) -> jax.Array:
    search = create_neighbor_search(config)
    grid = search.grid
    max_particles_per_cell = lattice_cell_capacity(
        grid.cell_size,
        config.boundary_spacing,
    )
    table = build_cell_table(
        grid,
        sample_positions,
        max_particles_per_cell,
    )
    candidates = build_fluid_pair_candidates_for_particles(grid, table, table.cell_ids)
    return _accumulate_sample_volumes(sample_positions, candidates, config.support_radius)


@jax.jit
def _accumulate_sample_volumes(
    sample_positions: jax.Array,
    candidates,
    support_radius: float,
) -> jax.Array:
    pi, pj = safe_candidate_indices(candidates)
    dx = sample_positions[pi] - sample_positions[pj]
    dist2 = jnp.sum(dx * dx, axis=1)
    valid = candidates.valid & (dist2 <= support_radius * support_radius)
    weights = cubic_kernel_value(jnp.sqrt(jnp.maximum(dist2, 0.0)), support_radius)
    weights = jnp.where(valid, weights, 0.0)
    rho_sum = jnp.zeros(sample_positions.shape[0], dtype=sample_positions.dtype)
    rho_sum = rho_sum.at[pi].add(weights)
    rho_sum = rho_sum.at[pj].add(weights)
    w0 = cubic_kernel_value(jnp.asarray(0.0, dtype=sample_positions.dtype), support_radius)
    return 1.0 / jnp.maximum(w0 + rho_sum, 1.0e-12)
