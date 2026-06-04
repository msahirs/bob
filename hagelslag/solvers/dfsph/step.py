from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from ...boundaries.rigid_dynamics import (
    apply_bender_no_slip_constraints,
    apply_bender_rigid_body_forces,
    has_dynamic_bender_body,
    integrate_bender_rigid_bodies,
)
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
    if params.use_bender_boundary and has_dynamic_bender_body(bender):
        params = params.with_bender(bender)
    active = params.particle_active_mask()
    gravity = jnp.asarray(params.gravity, dtype=params.dtype)
    neighbors = precompute_neighbors(params, positions)
    densities = compute_densities(params, neighbors)
    factors = compute_factors(params, neighbors)
    divergence_neighbors = neighbors
    velocities, _divergence_accel, divergence_pressure, pressure_rho2_v, div_iter, div_residual, div_actual = divergence_solve(
        params,
        neighbors,
        velocities,
        factors,
        pressure_rho2_v,
        dt,
    )

    accel = jnp.broadcast_to(gravity[None, :], velocities.shape)
    accel = jnp.where(active[:, None], accel, 0.0)
    viscosity_accel, viscosity_force_points, viscosity_forces, viscosity_body_id = compute_standard_viscosity_acceleration_and_boundary_forces(
        params,
        neighbors,
        positions,
        velocities,
        densities,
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
    )
    velocities = jnp.where(active[:, None], velocities, 0.0)
    if params.use_bender_boundary:
        div_points, div_forces, div_body_id = compute_boundary_pressure_force_samples(
            params,
            divergence_neighbors,
            positions,
            divergence_pressure,
        )
        pressure_points, pressure_forces, pressure_body_id = compute_boundary_pressure_force_samples(params, neighbors, positions, pressure)
        force_points = jnp.concatenate((div_points, viscosity_force_points, pressure_points), axis=0)
        forces = jnp.concatenate((div_forces, viscosity_forces, pressure_forces), axis=0)
        force_body_id = jnp.concatenate((div_body_id, viscosity_body_id, pressure_body_id), axis=0)
        bender = apply_bender_rigid_body_forces(bender, force_points, forces, force_body_id, gravity, dt)
        params = params.with_bender(bender)
        velocities, bender = apply_bender_no_slip_constraints(params, bender, neighbors, positions, velocities)
        bender = integrate_bender_rigid_bodies(params, bender, dt)
    positions = jnp.where(active[:, None], positions + dt * velocities, positions)
    positions = jax.lax.with_sharding_constraint(positions, P("particle", None))
    velocities = jax.lax.with_sharding_constraint(velocities, P("particle", None))
    densities = jax.lax.with_sharding_constraint(densities, P("particle"))
    pressure_rho2 = jax.lax.with_sharding_constraint(pressure_rho2, P("particle"))
    pressure_rho2_v = jax.lax.with_sharding_constraint(pressure_rho2_v, P("particle"))
    density_adv = jax.lax.with_sharding_constraint(density_adv, P("particle"))
    factors = jax.lax.with_sharding_constraint(factors, P("particle"))
    pressure_accel = jax.lax.with_sharding_constraint(pressure_accel, P("particle", None))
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
