from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from ...boundaries.bender2019 import Bender2019BoundarySet
from ...boundaries.rigid_dynamics import (
    apply_bender_no_slip_constraints,
    apply_bender_boundary_pressure_forces,
    has_dynamic_bender_body,
    integrate_bender_rigid_bodies,
)
from ...viscosity.standard import (
    compute_standard_viscosity_acceleration,
    compute_standard_viscosity_acceleration_and_boundary_forces,
)
from .neighbors import NeighborState, precompute_neighbors
from .operators import compute_densities, compute_factors, divergence_solve, pressure_solve
from .params import DFSPHParameters


def _dynamic_bender_pair_mask(bender, neighbors: NeighborState) -> jax.Array:
    if not isinstance(bender, Bender2019BoundarySet):
        return neighbors.boundary_valid

    mask = jnp.zeros_like(neighbors.boundary_valid)
    for body_index, body in enumerate(bender.bodies):
        if body.rigid_body.dynamic:
            mask = mask | (neighbors.boundary_body_id == body_index)
    return neighbors.boundary_valid & mask


def _apply_bender_gravity(bender, gravity: jax.Array, dt: jax.Array):
    if not isinstance(bender, Bender2019BoundarySet):
        rb = bender.rigid_body.add_force(bender.rigid_body.mass * gravity, dt)
        return bender.with_rigid_body(rb)

    updated_bodies = list(bender.bodies)
    for body_index, body in enumerate(bender.bodies):
        if body.rigid_body.dynamic:
            rb = body.rigid_body.add_force(body.rigid_body.mass * gravity, dt)
            updated_bodies[body_index] = body.with_rigid_body(rb)
    return Bender2019BoundarySet(tuple(updated_bodies))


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
    if params.use_bender_boundary and has_dynamic_bender_body(bender):
        params = params.with_bender(bender)
    active = params.particle_active_mask()
    gravity = jnp.asarray(params.gravity, dtype=params.dtype)
    neighbors = precompute_neighbors(params, positions)
    densities = compute_densities(params, neighbors, active)
    factors = compute_factors(params, neighbors)
    velocities, _divergence_accel, divergence_pressure, pressure_rho2_v, div_iter, div_residual, div_actual = divergence_solve(
        params,
        neighbors,
        velocities,
        factors,
        pressure_rho2_v,
        dt,
        active,
    )

    accel = jnp.broadcast_to(gravity[None, :], velocities.shape)
    accel = jnp.where(active[:, None], accel, 0.0)
    if params.use_bender_boundary:
        viscosity_accel = compute_standard_viscosity_acceleration(params, neighbors, positions, velocities, densities, active)
    else:
        viscosity_accel, _viscosity_force_points, _viscosity_forces, _viscosity_body_id = compute_standard_viscosity_acceleration_and_boundary_forces(
            params,
            neighbors,
            positions,
            velocities,
            densities,
            active,
        )
    accel = accel + viscosity_accel
    accel = jnp.where(active[:, None], accel, 0.0)
    dt_next = update_time_step_size_cfl(params, velocities, accel, dt)
    velocities = velocities + dt * accel
    velocities = jnp.where(active[:, None], velocities, 0.0)

    velocities, pressure_accel, pressure, pressure_rho2, density_adv, pressure_iter, pressure_residual, pressure_actual = pressure_solve(
        params,
        neighbors,
        densities,
        velocities,
        factors,
        pressure_rho2,
        dt,
        active,
    )
    velocities = jnp.where(active[:, None], velocities, 0.0)
    if params.use_bender_boundary:
        dynamic_pair_mask = _dynamic_bender_pair_mask(bender, neighbors)

        def apply_contacting_bender(_: None):
            updated_bender = apply_bender_boundary_pressure_forces(
                params,
                bender,
                neighbors,
                positions,
                divergence_pressure,
                pressure,
                gravity,
                dt,
            )
            updated_params = params.with_bender(updated_bender)
            updated_velocities, updated_bender = apply_bender_no_slip_constraints(
                updated_params,
                updated_bender,
                neighbors,
                positions,
                velocities,
            )
            return updated_velocities, updated_bender

        def apply_free_bender(_: None):
            return velocities, _apply_bender_gravity(bender, gravity, dt)

        velocities, bender = jax.lax.cond(jnp.any(dynamic_pair_mask), apply_contacting_bender, apply_free_bender, None)
        params = params.with_bender(bender)
        bender = integrate_bender_rigid_bodies(params, bender, dt)
    positions = jnp.where(active[:, None], positions + dt * velocities, positions)
    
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
    init = (
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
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
            dt,
            *_diagnostics,
            bender,
        ) = carry
        (
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            _density_adv,
            _factors,
            _pressure_accel,
            dt_next,
            pressure_iter,
            pressure_residual,
            pressure_actual,
            div_iter,
            div_residual,
            div_actual,
            max_velocity,
            overflow_count,
            bender,
        ) = _step_core(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)
        return (
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            dt_next,
            pressure_iter,
            pressure_residual,
            pressure_actual,
            div_iter,
            div_residual,
            div_actual,
            max_velocity,
            overflow_count,
            bender,
        )

    return jax.lax.fori_loop(0, steps, body, init, unroll=1)


def make_precompute_function(params: DFSPHParameters, in_shardings=None, out_shardings=None):
    # Always jit the precompute function for performance. Sharding is optional.
    if in_shardings is not None:
        return jax.jit(lambda positions: _precompute_fn(params, positions), in_shardings=in_shardings, out_shardings=out_shardings)
    return jax.jit(lambda positions: _precompute_fn(params, positions))


def make_step_function(params: DFSPHParameters, in_shardings=None, out_shardings=None):
    def fn(bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt):
        return _step_fn(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)
    return jax.jit(fn, donate_argnums=(1, 2, 3, 4, 5), in_shardings=in_shardings, out_shardings=out_shardings) if in_shardings is not None else jax.jit(fn, donate_argnums=(1, 2, 3, 4, 5))


def make_steps_function(params: DFSPHParameters, in_shardings=None, out_shardings=None):
    def fn(bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, steps):
        return _run_steps_fn(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, steps)
    return jax.jit(fn, static_argnames=("steps",), donate_argnums=(1, 2, 3, 4, 5), in_shardings=in_shardings, out_shardings=out_shardings) if in_shardings is not None else jax.jit(fn, static_argnames=("steps",), donate_argnums=(1, 2, 3, 4, 5))
