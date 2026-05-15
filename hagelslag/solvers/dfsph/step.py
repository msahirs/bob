from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ...viscosity.standard import compute_standard_viscosity_acceleration
from .neighbors import NeighborState, precompute_neighbors
from .operators import compute_densities, compute_factors, divergence_solve, pressure_solve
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
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, ...]:
    gravity = jnp.asarray(params.gravity, dtype=params.dtype)
    neighbors = precompute_neighbors(params, positions)
    densities = compute_densities(params, neighbors)
    factors = compute_factors(params, neighbors)
    velocities, _divergence_accel, pressure_rho2_v, div_iter, div_residual, div_actual = divergence_solve(
        params,
        neighbors,
        velocities,
        factors,
        pressure_rho2_v,
        dt,
    )

    accel = jnp.broadcast_to(gravity[None, :], velocities.shape)
    accel = accel + compute_standard_viscosity_acceleration(params, neighbors, positions, velocities, densities)
    dt_next = update_time_step_size_cfl(params, velocities, accel, dt)
    velocities = velocities + dt * accel

    velocities, pressure_accel, pressure_rho2, density_adv, pressure_iter, pressure_residual, pressure_actual = pressure_solve(
        params,
        neighbors,
        densities,
        velocities,
        factors,
        pressure_rho2,
        dt,
    )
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
    )


@partial(jax.jit, donate_argnums=(1, 2, 3, 4, 5))
def _step_fn(
    params: DFSPHParameters,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, ...]:
    return _step_core(params, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)


@partial(jax.jit, static_argnames=("steps",), donate_argnums=(1, 2, 3, 4, 5))
def _run_steps_fn(
    params: DFSPHParameters,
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
        ) = carry
        return _step_core(params, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt)

    return jax.lax.fori_loop(0, steps, body, init, unroll=min(steps, 5))


def make_precompute_function(params: DFSPHParameters):
    return lambda positions: _precompute_fn(params, positions)


def make_step_function(params: DFSPHParameters):
    return lambda positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt: _step_fn(
        params,
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        dt,
    )


def make_steps_function(params: DFSPHParameters):
    return lambda positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, steps: _run_steps_fn(
        params,
        positions,
        velocities,
        densities,
        pressure_rho2,
        pressure_rho2_v,
        dt,
        steps,
    )
