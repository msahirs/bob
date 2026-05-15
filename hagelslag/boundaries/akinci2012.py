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
from .base import BoundaryModel
from .rigid_body import RigidBodyState
from .shell import make_boundary_shell


class BoundaryModelAkinci2012(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        rigid_body = RigidBodyState.identity_box(
            jnp.asarray(config.domain_min, dtype=jnp.float32),
            jnp.asarray(config.domain_max, dtype=jnp.float32),
        )
        super().__init__(rigid_body)
        self.config = config
        self._sample_positions = make_boundary_shell(config)
        self._sample_volumes = _compute_akinci_sample_volumes(config, self._sample_positions)

    @property
    def sample_positions(self) -> jax.Array:
        return self._sample_positions

    @property
    def sample_volumes(self) -> jax.Array:
        return self._sample_volumes

    def update_for_fluid(self, positions: jax.Array, velocities: jax.Array) -> None:
        del positions, velocities


def _compute_akinci_sample_volumes(config: DamBreakConfig, sample_positions: jax.Array) -> jax.Array:
    search = create_neighbor_search(config)
    grid = search.grid
    max_particles_per_cell = lattice_cell_capacity(
        grid.cell_size,
        config.boundary_spacing,
        config.boundary_max_particles_per_cell,
    )
    table = build_cell_table(
        grid,
        sample_positions,
        max_particles_per_cell,
    )
    candidates = build_fluid_pair_candidates_for_particles(grid, table, table.cell_ids)
    return _accumulate_akinci_sample_volumes(sample_positions, candidates, config.support_radius)


@jax.jit
def _accumulate_akinci_sample_volumes(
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
