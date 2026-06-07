from __future__ import annotations

import jax
import jax.numpy as jnp

from ..search.jax_utils import scatter_pair_vector
from ..solvers.dfsph.neighbors import NeighborState
from ..solvers.dfsph.params import DFSPHParameters


def compute_standard_viscosity_acceleration(
    params: DFSPHParameters,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    active: jax.Array | None = None,
) -> jax.Array:
    accel, _, _, _ = compute_standard_viscosity_acceleration_and_boundary_forces(
        params,
        pre,
        positions,
        velocities,
        densities,
        active,
    )
    return accel


def compute_standard_viscosity_acceleration_and_boundary_forces(
    params: DFSPHParameters,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    active: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    if active is None:
        active = params.particle_active_mask()
    vel_diff = velocities[pre.fluid_pair_i] - velocities[pre.fluid_pair_j]
    vel_proj = jnp.sum(vel_diff * pre.fluid_displacements, axis=1)
    coeff_i = pre.fluid_visc_scales * vel_proj / jnp.maximum(densities[pre.fluid_pair_j], 1.0e-9)
    coeff_j = pre.fluid_visc_scales * vel_proj / jnp.maximum(densities[pre.fluid_pair_i], 1.0e-9)
    pair_accel_i = coeff_i[:, None] * pre.fluid_volume_gradients
    pair_accel_j = -coeff_j[:, None] * pre.fluid_volume_gradients
    accel = scatter_pair_vector(params.particle_count, pre.fluid_pair_i, pre.fluid_pair_j, pair_accel_i, pair_accel_j)
    accel = jnp.where(active[:, None], accel, 0.0)

    if params.use_bender_boundary:
        del positions, velocities
        return (
            accel,
            jnp.zeros((0, 3), dtype=params.dtype),
            jnp.zeros((0, 3), dtype=params.dtype),
            jnp.zeros(0, dtype=jnp.int32),
        )

    boundary_vel_diff = velocities[pre.boundary_owner] - pre.boundary_pair_velocities
    boundary_vel_proj = jnp.sum(boundary_vel_diff * pre.boundary_displacements, axis=1)
    h2 = params.support_radius * params.support_radius
    boundary_scale = 10.0 * params.boundary_viscosity * params.density0 / (pre.boundary_dist2 + 0.01 * h2)
    boundary_coeff = boundary_scale * boundary_vel_proj / jnp.maximum(densities[pre.boundary_owner], 1.0e-9)
    boundary_accel = boundary_coeff[:, None] * pre.boundary_volume_gradients
    boundary_accel = jnp.where(pre.boundary_valid[:, None], boundary_accel, 0.0)
    sample_positions = positions[pre.boundary_owner] - pre.boundary_displacements
    sample_forces = -jnp.asarray(params.density0 * params.fluid_volume, dtype=params.dtype) * boundary_accel
    accel = accel.at[pre.boundary_owner].add(boundary_accel)
    return jnp.where(active[:, None], accel, 0.0), sample_positions, sample_forces, pre.boundary_body_id
