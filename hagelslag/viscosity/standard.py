from __future__ import annotations

import jax
import jax.numpy as jnp

from ..boundaries.bender2019 import Bender2019RuntimeData, bender_point_velocity_local
from ..search.jax_utils import scatter_pair_vector
from ..solvers.dfsph.neighbors import NeighborState
from ..solvers.dfsph.params import DFSPHParameters
from ..solvers.kernels import cubic_kernel_gradient


def _orthogonal_vectors(normals: jax.Array) -> tuple[jax.Array, jax.Array]:
    ref_x = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=normals.dtype), normals.shape)
    ref_y = jnp.broadcast_to(jnp.asarray((0.0, 1.0, 0.0), dtype=normals.dtype), normals.shape)
    ref = jnp.where((jnp.abs(normals[:, 0]) < 0.9)[:, None], ref_x, ref_y)
    t1 = jnp.cross(normals, ref)
    t1 = t1 / jnp.maximum(jnp.linalg.norm(t1, axis=1, keepdims=True), 1.0e-12)
    return t1, jnp.cross(normals, t1)


def _compute_bender_boundary_viscosity(
    params: DFSPHParameters,
    bender: Bender2019RuntimeData,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
) -> jax.Array:
    h = jnp.asarray(params.support_radius, dtype=params.dtype)
    h2 = h * h
    xi = positions
    xixj = pre.boundary_displacements
    nl = jnp.linalg.norm(xixj, axis=1)
    valid = pre.boundary_valid & (nl > 1.0e-4)

    normal = -xixj / jnp.maximum(nl[:, None], 1.0e-12)
    t1, t2 = _orthogonal_vectors(normal)
    dist = (1.0 - nl / h) * h
    sample_offsets = jnp.stack((-t1 * dist[:, None], t1 * dist[:, None], -t2 * dist[:, None], t2 * dist[:, None]), axis=1)
    sample_displacements = xixj[:, None, :] - sample_offsets
    gradients = cubic_kernel_gradient(sample_displacements.reshape(-1, 3), h).reshape(sample_displacements.shape)
    local_xi = xi - bender.rigid_position[None, :]
    local_sample_positions = local_xi[:, None, :] - sample_displacements
    sample_velocities = bender_point_velocity_local(bender, local_sample_positions.reshape(-1, 3)).reshape(sample_displacements.shape)

    velocity_diff = velocities[:, None, :] - sample_velocities
    velocity_projection = jnp.sum(velocity_diff * sample_displacements, axis=2)
    dist2 = jnp.sum(sample_displacements * sample_displacements, axis=2)
    volume = 0.25 * pre.boundary_volumes
    coeff = 10.0 * params.boundary_viscosity * volume[:, None] * velocity_projection / (dist2 + 0.01 * h2)
    sample_accel = jnp.sum(coeff[:, :, None] * gradients, axis=1)
    return jnp.where(valid[:, None], sample_accel, 0.0)


def compute_standard_viscosity_acceleration(
    params: DFSPHParameters,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
) -> jax.Array:
    vel_diff = velocities[pre.fluid_pair_i] - velocities[pre.fluid_pair_j]
    vel_proj = jnp.sum(vel_diff * pre.fluid_displacements, axis=1)
    coeff_i = pre.fluid_visc_scales * vel_proj / jnp.maximum(densities[pre.fluid_pair_j], 1.0e-9)
    coeff_j = pre.fluid_visc_scales * vel_proj / jnp.maximum(densities[pre.fluid_pair_i], 1.0e-9)
    pair_accel_i = coeff_i[:, None] * pre.fluid_volume_gradients
    pair_accel_j = -coeff_j[:, None] * pre.fluid_volume_gradients
    accel = scatter_pair_vector(params.particle_count, pre.fluid_pair_i, pre.fluid_pair_j, pair_accel_i, pair_accel_j)

    if params.use_bender_boundary:
        if params.bender is None:
            raise ValueError("Bender boundary viscosity requires Bender2019RuntimeData.")
        return accel + _compute_bender_boundary_viscosity(params, params.bender, pre, positions, velocities)

    boundary_vel_diff = velocities[pre.boundary_owner] - pre.boundary_pair_velocities
    boundary_vel_proj = jnp.sum(boundary_vel_diff * pre.boundary_displacements, axis=1)
    h2 = params.support_radius * params.support_radius
    boundary_scale = 10.0 * params.boundary_viscosity * params.density0 / (pre.boundary_dist2 + 0.01 * h2)
    boundary_coeff = boundary_scale * boundary_vel_proj / jnp.maximum(densities[pre.boundary_owner], 1.0e-9)
    boundary_accel = boundary_coeff[:, None] * pre.boundary_volume_gradients
    return accel.at[pre.boundary_owner].add(boundary_accel)
