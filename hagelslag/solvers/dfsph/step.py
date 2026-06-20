from __future__ import annotations

import jax
import jax.numpy as jnp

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
from .neighbors import NeighborState, assemble_neighbor_state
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


def build_neighbors_from_pairs(
    params: DFSPHParameters,
    positions: jax.Array,
    fluid_pair_i: jax.Array,
    fluid_pair_j: jax.Array,
    fluid_valid: jax.Array,
) -> NeighborState:
    """Assemble the NeighborState from the neighbour search's fluid pair list.

    Displacements/dist2 are computed here in the solver precision; the analytic bender
    boundary is built in JAX. This is the single bridge between any NeighborSearch (today
    CompactNSearch on the host, a CUDA search later) and the physics.
    """
    displacements = positions[fluid_pair_i] - positions[fluid_pair_j]
    dist2 = jnp.sum(displacements * displacements, axis=1)
    cell_ids = jnp.zeros(params.particle_count, dtype=jnp.int32)  # bender boundary is analytic
    return assemble_neighbor_state(
        params, positions, cell_ids, fluid_pair_i, fluid_pair_j, fluid_valid,
        displacements, dist2, jnp.asarray(0, dtype=jnp.int32),
    )


def step(
    params: DFSPHParameters,
    bender,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
    fluid_pair_i: jax.Array,
    fluid_pair_j: jax.Array,
    fluid_valid: jax.Array,
) -> tuple[jax.Array, ...]:
    """One DFSPH step (SPlisHSPlasH TimeStepDFSPH::step): density, divergence-free solve,
    non-pressure forces, constant-density pressure solve, rigid-body coupling, integrate."""
    if params.use_bender_boundary and has_dynamic_bender_body(bender):
        params = params.with_bender(bender)
    neighbors = build_neighbors_from_pairs(params, positions, fluid_pair_i, fluid_pair_j, fluid_valid)

    active = params.particle_active_mask()
    gravity = jnp.asarray(params.gravity, dtype=params.dtype)
    densities = compute_densities(params, neighbors, active)
    factors = compute_factors(params, neighbors)
    velocities, divergence_pressure, pressure_rho2_v, div_iter, div_residual, div_actual = divergence_solve(
        params, neighbors, velocities, factors, pressure_rho2_v, dt, active,
    )

    accel = jnp.broadcast_to(gravity[None, :], velocities.shape)
    accel = jnp.where(active[:, None], accel, 0.0)
    if params.use_bender_boundary:
        viscosity_accel = compute_standard_viscosity_acceleration(params, neighbors, positions, velocities, densities, active)
    else:
        viscosity_accel, _fp, _ff, _fb = compute_standard_viscosity_acceleration_and_boundary_forces(
            params, neighbors, positions, velocities, densities, active,
        )
    accel = jnp.where(active[:, None], accel + viscosity_accel, 0.0)
    dt_next = update_time_step_size_cfl(params, velocities, accel, dt)
    velocities = jnp.where(active[:, None], velocities + dt * accel, 0.0)

    velocities, pressure, pressure_rho2, pressure_iter, pressure_residual, pressure_actual = pressure_solve(
        params, neighbors, densities, velocities, factors, pressure_rho2, dt, active,
    )
    velocities = jnp.where(active[:, None], velocities, 0.0)

    if params.use_bender_boundary:
        dynamic_pair_mask = _dynamic_bender_pair_mask(bender, neighbors)

        def apply_contacting_bender(_: None):
            updated_bender = apply_bender_boundary_pressure_forces(
                params, bender, neighbors, positions, divergence_pressure, pressure, gravity, dt,
            )
            updated_velocities, updated_bender = apply_bender_no_slip_constraints(
                params.with_bender(updated_bender), updated_bender, neighbors, positions, velocities,
            )
            return updated_velocities, updated_bender

        def apply_free_bender(_: None):
            return velocities, _apply_bender_gravity(bender, gravity, dt)

        velocities, bender = jax.lax.cond(jnp.any(dynamic_pair_mask), apply_contacting_bender, apply_free_bender, None)
        bender = integrate_bender_rigid_bodies(params.with_bender(bender), bender, dt)

    positions = jnp.where(active[:, None], positions + dt * velocities, positions)
    max_velocity = jnp.sqrt(jnp.max(jnp.sum(velocities * velocities, axis=1)))
    return (
        positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt_next,
        pressure_iter, pressure_residual, pressure_actual,
        div_iter, div_residual, div_actual,
        max_velocity, neighbors.overflow_count, bender,
    )


def make_step_function(params: DFSPHParameters):
    """The one jitted DFSPH step, compiled once against the fixed pair-buffer shape."""
    def fn(bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, fluid_pair_i, fluid_pair_j, fluid_valid):
        return step(params, bender, positions, velocities, densities, pressure_rho2, pressure_rho2_v, dt, fluid_pair_i, fluid_pair_j, fluid_valid)

    return jax.jit(fn, donate_argnums=(1, 2, 3, 4, 5))


def make_neighbors_function(params: DFSPHParameters):
    """Jitted NeighborState builder for inspection (compute_densities, tests)."""
    def fn(positions, fluid_pair_i, fluid_pair_j, fluid_valid):
        return build_neighbors_from_pairs(params, positions, fluid_pair_i, fluid_pair_j, fluid_valid)

    return jax.jit(fn)
