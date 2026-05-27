from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ...boundaries.bender2019 import Bender2019BoundarySet
from ...viscosity.standard import compute_standard_viscosity_acceleration_and_boundary_forces
from .neighbors import NeighborState, precompute_neighbors
from .operators import compute_boundary_pressure_force_samples, compute_densities, compute_factors, divergence_solve, pressure_solve
from .params import DFSPHParameters


def update_time_step_size_cfl(
    params: DFSPHParameters,
    velocities: jax.Array,
    accelerations: jax.Array,
    dt: jax.Array,
) -> jax.Array:
    if params.cfl_min_time_step_size == params.cfl_max_time_step_size:
        return jnp.asarray(params.cfl_min_time_step_size, dtype=params.dtype)
    predicted = velocities + accelerations * dt
    max_vel_sq = jnp.maximum(jnp.max(jnp.sum(predicted * predicted, axis=1)), 1.0e-9)
    h = params.cfl_factor * 0.4 * (params.particle_diameter / jnp.sqrt(max_vel_sq))
    h = jnp.minimum(h, params.cfl_max_time_step_size)
    return jnp.maximum(h, params.cfl_min_time_step_size)


@jax.jit
def _precompute_fn(params: DFSPHParameters, positions: jax.Array) -> NeighborState:
    return precompute_neighbors(params, positions)


def _step_core(
    params: DFSPHParameters,
    bender,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, ...]:
    if params.use_bender_boundary:
        params = params.with_bender(bender)
    gravity = jnp.asarray(params.gravity, dtype=params.dtype)
    neighbors = precompute_neighbors(params, positions)
    densities = compute_densities(params, neighbors)
    factors = compute_factors(params, neighbors)
    velocities, _divergence_accel, divergence_pressure, pressure_rho2_v, div_iter, div_residual, div_actual = divergence_solve(
        params,
        neighbors,
        velocities,
        factors,
        pressure_rho2_v,
        dt,
    )

    accel = jnp.broadcast_to(gravity[None, :], velocities.shape)
    viscosity_accel, viscosity_force_points, viscosity_forces, viscosity_body_id = compute_standard_viscosity_acceleration_and_boundary_forces(
        params,
        neighbors,
        positions,
        velocities,
        densities,
    )
    accel = accel + viscosity_accel
    dt_next = update_time_step_size_cfl(params, velocities, accel, dt)
    velocities = velocities + dt * accel

    velocities, pressure_accel, pressure, pressure_rho2, density_adv, pressure_iter, pressure_residual, pressure_actual = pressure_solve(
        params,
        neighbors,
        densities,
        velocities,
        factors,
        pressure_rho2,
        dt,
    )
    if params.use_bender_boundary:
        div_points, div_forces, div_body_id = compute_boundary_pressure_force_samples(params, neighbors, positions, divergence_pressure)
        pressure_points, pressure_forces, pressure_body_id = compute_boundary_pressure_force_samples(params, neighbors, positions, pressure)
        force_points = jnp.concatenate((div_points, viscosity_force_points, pressure_points), axis=0)
        forces = jnp.concatenate((div_forces, viscosity_forces, pressure_forces), axis=0)
        force_body_id = jnp.concatenate((div_body_id, viscosity_body_id, pressure_body_id), axis=0)
        bender = _advance_bender_bodies(bender, force_points, forces, force_body_id, gravity, dt)
    positions = positions + dt * velocities
    max_velocity = jnp.sqrt(jnp.max(jnp.sum(velocities * velocities, axis=1)))
    return (
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        density_adv,
        factors,
        pressure_accel,
        dt_next,
        pressure_iter,
        pressure_residual,
        pressure_actual,
        div_iter,
        div_residual,
        div_actual,
        max_velocity,
        neighbors.overflow_count,
        bender,
    )


def _advance_bender_bodies(
    bender,
    force_points: jax.Array,
    forces: jax.Array,
    body_id: jax.Array,
    gravity: jax.Array,
    dt: jax.Array,
):
    if isinstance(bender, Bender2019BoundarySet):
        updated = bender
        container = bender.bodies[0] if bender.bodies else None
        for index, body in enumerate(bender.bodies):
            body_forces = jnp.where((body_id == index)[:, None], forces, 0.0)
            rigid_body = body.rigid_body.apply_forces_at(force_points, body_forces, dt)
            rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt).integrate(dt)
            updated_body = body.with_rigid_body(rigid_body)
            if index != 0 and container is not None:
                updated_body = _confine_box_body_to_container(updated_body, container)
            updated = updated.with_body(index, updated_body)
        return updated
    rigid_body = bender.rigid_body.apply_forces_at(force_points, forces, dt)
    rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt).integrate(dt)
    return bender.with_rigid_body(rigid_body)


def _box_corners(box_min: jax.Array, box_max: jax.Array) -> jax.Array:
    x0, y0, z0 = box_min
    x1, y1, z1 = box_max
    return jnp.asarray(
        (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ),
        dtype=box_min.dtype,
    )


def _confine_box_body_to_container(body, container):
    body_corners = body.rigid_body.local_to_world(_box_corners(body.box_min, body.box_max))
    container_corners = container.rigid_body.local_to_world(_box_corners(container.box_min, container.box_max))
    body_min = jnp.min(body_corners, axis=0)
    body_max = jnp.max(body_corners, axis=0)
    container_min = jnp.min(container_corners, axis=0)
    container_max = jnp.max(container_corners, axis=0)

    lower_hit = body_min < container_min
    upper_hit = body_max > container_max
    shift = jnp.where(lower_hit, container_min - body_min, 0.0)
    shift = shift + jnp.where(upper_hit, container_max - body_max, 0.0)
    velocity, angular_velocity = _resolve_box_container_contact_velocity(body, body_corners, container_min, container_max)
    return body.with_rigid_body(
        body.rigid_body.with_kinematics(
            position=body.rigid_body.position + shift,
            velocity=velocity,
            angular_velocity=angular_velocity,
        )
    )


def _resolve_box_container_contact_velocity(body, body_corners, container_min, container_max):
    lower_active = body_corners < container_min[None, :]
    upper_active = body_corners > container_max[None, :]
    contact_masks = jnp.concatenate((lower_active.T, upper_active.T), axis=0)
    normals = jnp.concatenate((jnp.eye(3, dtype=body_corners.dtype), -jnp.eye(3, dtype=body_corners.dtype)), axis=0)
    inv_mass = jnp.where(body.rigid_body.dynamic, 1.0 / jnp.maximum(body.rigid_body.mass, 1.0e-12), 0.0)
    inertia_inverse = body.rigid_body.world_inertia_inverse()

    def apply_contact(index: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        velocity, angular_velocity = carry
        mask = contact_masks[index]
        mask_f = mask.astype(body_corners.dtype)
        active_count = jnp.sum(mask_f)
        active = active_count > 0.0
        point = jnp.sum(body_corners * mask_f[:, None], axis=0) / jnp.maximum(active_count, 1.0)
        normal = normals[index]
        rel = point - body.rigid_body.position
        point_velocity = velocity + jnp.cross(angular_velocity, rel)
        normal_velocity = jnp.dot(point_velocity, normal)
        rel_cross_normal = jnp.cross(rel, normal)
        angular_term = jnp.cross(inertia_inverse @ rel_cross_normal, rel)
        denominator = inv_mass + jnp.dot(normal, angular_term)
        impulse = -normal_velocity / jnp.maximum(denominator, 1.0e-12)
        impulse = jnp.where(active & (normal_velocity < 0.0), impulse, 0.0)
        velocity = velocity + impulse * inv_mass * normal
        angular_velocity = angular_velocity + inertia_inverse @ (impulse * rel_cross_normal)
        return velocity, angular_velocity

    return jax.lax.fori_loop(
        0,
        contact_masks.shape[0],
        apply_contact,
        (body.rigid_body.velocity, body.rigid_body.angular_velocity),
    )


@partial(jax.jit, donate_argnums=(2, 3, 4, 5, 6))
def _step_fn(
    params: DFSPHParameters,
    bender,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, ...]:
    return _step_core(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)


@partial(jax.jit, static_argnames=("steps",), donate_argnums=(2, 3, 4, 5, 6))
def _run_steps_fn(
    params: DFSPHParameters,
    bender,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
    steps: int,
) -> tuple[jax.Array, ...]:
    zeros_scalar = jnp.asarray(0.0, dtype=params.dtype)
    zeros_int = jnp.asarray(0, dtype=jnp.int32)
    zeros_vec = jnp.zeros_like(positions)
    zeros_particle = jnp.zeros_like(densities)
    init = (
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        zeros_particle,
        zeros_particle,
        zeros_vec,
        dt,
        zeros_int,
        zeros_scalar,
        zeros_scalar,
        zeros_int,
        zeros_scalar,
        zeros_scalar,
        zeros_scalar,
        zeros_int,
        bender,
    )

    def body(_: int, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        (
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            _density_adv,
            _factors,
            _pressure_accel,
            dt,
            *_diagnostics,
            bender,
        ) = carry
        return _step_core(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)

    return jax.lax.fori_loop(0, steps, body, init, unroll=min(steps, 5))


def make_precompute_function(params: DFSPHParameters):
    return lambda positions: _precompute_fn(params, positions)


def make_step_function(params: DFSPHParameters):
    return lambda bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt: _step_fn(
        params,
        bender,
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        dt,
    )


def make_steps_function(params: DFSPHParameters):
    return lambda bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, steps: _run_steps_fn(
        params,
        bender,
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        dt,
        steps,
    )
