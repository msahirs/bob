from __future__ import annotations

import jax
import jax.numpy as jnp

from ..boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData
from ..search.jax_utils import scatter_pair_vector
from ..solvers.kernels import cubic_kernel_gradient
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
        boundary_accel, sample_positions, sample_forces, body_id = _compute_bender_boundary_viscosity(
            params,
            pre,
            positions,
            velocities,
        )
        accel = accel.at[pre.boundary_owner].add(boundary_accel)
        return jnp.where(active[:, None], accel, 0.0), sample_positions, sample_forces, body_id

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


def _orthogonal_vectors(normals: jax.Array) -> tuple[jax.Array, jax.Array]:
    ref_x = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=normals.dtype), normals.shape)
    ref_y = jnp.broadcast_to(jnp.asarray((0.0, 1.0, 0.0), dtype=normals.dtype), normals.shape)
    ref = jnp.where((jnp.abs(normals[:, 0]) < 0.9)[:, None], ref_x, ref_y)
    t1 = jnp.cross(normals, ref)
    t1 = t1 / jnp.maximum(jnp.linalg.norm(t1, axis=1, keepdims=True), 1.0e-12)
    return t1, jnp.cross(normals, t1)


def _bender_point_velocity(
    bender: Bender2019RuntimeData | Bender2019BoundarySet | None,
    body_id: jax.Array,
    sample_positions: jax.Array,
) -> jax.Array:
    if bender is None:
        return jnp.zeros_like(sample_positions)
    if not isinstance(bender, Bender2019BoundarySet):
        if not bender.rigid_body.dynamic:
            return jnp.zeros_like(sample_positions)
        return bender.rigid_body.point_velocity(sample_positions)

    velocities = jnp.zeros_like(sample_positions)
    for index, body in enumerate(bender.bodies):
        if body.rigid_body.dynamic:
            body_velocities = body.rigid_body.point_velocity(sample_positions)
        else:
            body_velocities = jnp.zeros_like(sample_positions)
        velocities = jnp.where((body_id == index)[:, None], body_velocities, velocities)
    return velocities


def _compute_bender_boundary_viscosity(
    params: DFSPHParameters,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    x_i = positions[pre.boundary_owner]
    x_j = x_i - pre.boundary_displacements
    x_ix_j = pre.boundary_displacements
    normal_length = jnp.linalg.norm(x_ix_j, axis=1)
    valid = pre.boundary_valid & (normal_length > 1.0e-4)
    normal = -x_ix_j / jnp.maximum(normal_length[:, None], 1.0e-12)
    t1, t2 = _orthogonal_vectors(normal)
    support_radius = jnp.asarray(params.support_radius, dtype=params.dtype)
    dist = (1.0 - normal_length / support_radius) * support_radius

    sample_positions = jnp.stack(
        (
            x_j - t1 * dist[:, None],
            x_j + t1 * dist[:, None],
            x_j - t2 * dist[:, None],
            x_j + t2 * dist[:, None],
        ),
        axis=0,
    )
    x_i_samples = x_i[None, :, :] - sample_positions
    flat_sample_positions = jnp.reshape(sample_positions, (-1, 3))
    flat_body_id = jnp.tile(pre.boundary_body_id, 4)
    sample_velocities = jnp.reshape(
        _bender_point_velocity(params.bender, flat_body_id, flat_sample_positions),
        sample_positions.shape,
    )
    velocity_difference = velocities[pre.boundary_owner][None, :, :] - sample_velocities
    gradients = cubic_kernel_gradient(x_i_samples, support_radius)
    h2 = support_radius * support_radius
    projected = jnp.sum(velocity_difference * x_i_samples, axis=2)
    denom = jnp.sum(x_i_samples * x_i_samples, axis=2) + 0.01 * h2
    volume = 0.25 * pre.boundary_volumes[None, :]
    coeff = 10.0 * params.boundary_viscosity * volume * projected / denom
    sample_accel = coeff[:, :, None] * gradients
    sample_accel = jnp.where(valid[None, :, None], sample_accel, 0.0)
    boundary_accel = jnp.sum(sample_accel, axis=0)

    flat_accel = jnp.reshape(sample_accel, (-1, 3))
    mass = jnp.asarray(params.density0 * params.fluid_volume, dtype=params.dtype)
    flat_forces = -mass * flat_accel
    return boundary_accel, flat_sample_positions, flat_forces, flat_body_id
