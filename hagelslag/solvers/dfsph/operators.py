from __future__ import annotations

import jax
import jax.numpy as jnp

from ..kernels import cubic_kernel_value
from .neighbors import NeighborState
from .params import DFSPHParameters
from ...search.jax_utils import scatter_pair_scalar, scatter_pair_vector


def _active_mean(params: DFSPHParameters, values: jax.Array, active: jax.Array) -> jax.Array:
    mask = active.astype(values.dtype)
    total = jnp.sum(jnp.where(mask > 0.0, values, 0.0))
    count = jnp.asarray(max(params.active_count, 1), dtype=values.dtype)
    return total / count


def compute_densities(params: DFSPHParameters, pre: NeighborState, active: jax.Array | None = None) -> jax.Array:
    w0 = cubic_kernel_value(jnp.asarray(0.0, dtype=params.dtype), params.support_radius)
    rho = params.fluid_volume * (w0 + pre.fluid_kernel_sum) + pre.boundary_kernel_weighted_sum
    if active is None:
        active = params.particle_active_mask()
    return jnp.where(active, params.density0 * rho, params.density0)


def compute_factors(params: DFSPHParameters, pre: NeighborState) -> jax.Array:
    grad_p_i = pre.fluid_volume_grad_sum + pre.boundary_grad_sum
    sum_grad_p_k = pre.fluid_volume_grad_sq_sum
    sum_grad_p_k += jnp.sum(grad_p_i * grad_p_i, axis=1)
    return jnp.where(sum_grad_p_k > 1.0e-9, 1.0 / sum_grad_p_k, 0.0)


def compute_density_change(
    params: DFSPHParameters,
    pre: NeighborState,
    velocities: jax.Array,
    active: jax.Array | None = None,
) -> jax.Array:
    vel_diff = velocities[pre.fluid_pair_i] - velocities[pre.fluid_pair_j]
    contrib = jnp.sum(vel_diff * pre.fluid_volume_gradients, axis=1)
    change = scatter_pair_scalar(params.particle_count, pre.fluid_pair_i, pre.fluid_pair_j, contrib, contrib)
    change += jnp.sum(velocities * pre.boundary_grad_sum, axis=1)
    change -= pre.boundary_velocity_grad_sum
    if active is None:
        active = params.particle_active_mask()
    return jnp.where(active, change, 0.0)


def compute_pressure_accel(
    params: DFSPHParameters,
    pre: NeighborState,
    pressure_rho2: jax.Array,
    active: jax.Array | None = None,
) -> jax.Array:
    coeff = -(pressure_rho2[pre.fluid_pair_i] + pressure_rho2[pre.fluid_pair_j])
    pair_accel = coeff[:, None] * pre.fluid_volume_gradients
    accel = scatter_pair_vector(params.particle_count, pre.fluid_pair_i, pre.fluid_pair_j, pair_accel, -pair_accel)
    accel -= pressure_rho2[:, None] * pre.boundary_grad_sum
    if active is None:
        active = params.particle_active_mask()
    return jnp.where(active[:, None], accel, 0.0)


def compute_boundary_pressure_force_samples(
    params: DFSPHParameters,
    pre: NeighborState,
    positions: jax.Array,
    pressure_rho2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    owner = pre.boundary_owner
    sample_positions = positions[owner] - pre.boundary_displacements
    pair_accel = -pressure_rho2[owner, None] * pre.boundary_volume_gradients
    forces = -jnp.asarray(params.density0 * params.fluid_volume, dtype=params.dtype) * pair_accel
    forces = jnp.where(pre.boundary_valid[:, None], forces, 0.0)
    return sample_positions, forces, pre.boundary_body_id


def compute_aij_pj(params: DFSPHParameters, pre: NeighborState, accel: jax.Array) -> jax.Array:
    accel_diff = accel[pre.fluid_pair_i] - accel[pre.fluid_pair_j]
    contrib = jnp.sum(accel_diff * pre.fluid_volume_gradients, axis=1)
    result = scatter_pair_scalar(params.particle_count, pre.fluid_pair_i, pre.fluid_pair_j, contrib, contrib)
    result += jnp.sum(accel * pre.boundary_grad_sum, axis=1)
    return result


def compute_pressure_accel_and_aij(
    params: DFSPHParameters,
    pre: NeighborState,
    pressure_rho2: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    accel = compute_pressure_accel(params, pre, pressure_rho2, active)
    return accel, compute_aij_pj(params, pre, accel)


def divergence_solve(
    params: DFSPHParameters,
    pre: NeighborState,
    velocities: jax.Array,
    factors: jax.Array,
    pressure_rho2_v: jax.Array,
    dt: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    density_change = jnp.maximum(compute_density_change(params, pre, velocities, active), 0.0)
    valid = (pre.total_neighbor_counts >= 20) & active
    density_change = jnp.where(valid, density_change, 0.0)
    factor = factors / dt
    warm_pressure = jnp.where(
        density_change > 0.0,
        0.5 * jnp.minimum(pressure_rho2_v, 0.5) / dt,
        0.0,
    )
    pressure = jnp.where(params.enable_divergence_warmstart, warm_pressure, density_change * factor)
    eta = (params.max_divergence_error_percent * 0.01 * params.density0) / dt
    init_avg = jnp.asarray(jnp.inf, dtype=params.dtype)

    def cond_fun(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        iterations, _, avg_error = carry
        return (iterations < params.min_divergence_iterations) | (
            (iterations < params.max_divergence_iterations) & (avg_error > eta)
        )

    def body_fun(carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        iterations, pressure_now, _ = carry
        _, aij = compute_pressure_accel_and_aij(params, pre, pressure_now, active)
        aij_pj = dt * aij
        residual = jnp.minimum(-density_change - aij_pj, 0.0)
        residual = jnp.where(valid, residual, 0.0)
        next_pressure = jnp.maximum(
            pressure_now - params.jacobi_omega * (-density_change - aij_pj) * factor,
            0.0,
        )
        avg_error = _active_mean(params, -params.density0 * residual, active)
        return iterations + 1, next_pressure, avg_error

    iterations, pressure, avg_error = jax.lax.while_loop(
        cond_fun,
        body_fun,
        (jnp.array(0, dtype=jnp.int32), pressure, init_avg),
    )
    pressure_accel = compute_pressure_accel(params, pre, pressure, active)
    velocities = velocities + dt * pressure_accel
    pressure_rho2_v = jnp.where(params.enable_divergence_warmstart & valid, pressure * dt, 0.0)
    initial_error = _active_mean(params, params.density0 * density_change, active)
    actual_error = jnp.where(iterations > 0, avg_error, initial_error)
    residual = actual_error
    return velocities, pressure_accel, pressure, pressure_rho2_v, iterations, residual, actual_error


def pressure_solve(
    params: DFSPHParameters,
    pre: NeighborState,
    densities: jax.Array,
    velocities: jax.Array,
    factors: jax.Array,
    pressure_rho2: jax.Array,
    dt: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    density_adv = densities / params.density0 + dt * compute_density_change(params, pre, velocities, active)
    factor = factors / (dt * dt)
    warm_pressure = jnp.where(
        density_adv > 1.0,
        0.5 * jnp.minimum(pressure_rho2, 0.00025) / (dt * dt),
        0.0,
    )
    cold_pressure = jnp.maximum(density_adv - 1.0, 0.0) * factor
    pressure = jnp.where(params.enable_pressure_warmstart, warm_pressure, cold_pressure)
    eta = params.max_density_error_percent * 0.01 * params.density0
    init_avg = jnp.asarray(jnp.inf, dtype=params.dtype)

    def cond_fun(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        iterations, _, avg_error = carry
        return (iterations < params.min_pressure_iterations) | (
            (iterations < params.max_pressure_iterations) & (avg_error > eta)
        )

    def body_fun(carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        iterations, pressure_now, _ = carry
        _, aij = compute_pressure_accel_and_aij(params, pre, pressure_now, active)
        aij_pj = dt * dt * aij
        residual = jnp.minimum(1.0 - density_adv - aij_pj, 0.0)
        next_pressure = jnp.maximum(
            pressure_now - params.jacobi_omega * (1.0 - density_adv - aij_pj) * factor,
            0.0,
        )
        avg_error = _active_mean(params, -params.density0 * residual, active)
        return iterations + 1, next_pressure, avg_error

    iterations, pressure, avg_error = jax.lax.while_loop(
        cond_fun,
        body_fun,
        (jnp.array(0, dtype=jnp.int32), pressure, init_avg),
    )
    pressure_accel = compute_pressure_accel(params, pre, pressure, active)
    velocities = velocities + dt * pressure_accel
    compressed = (density_adv > 1.0) & active
    pressure_rho2 = jnp.where(params.enable_pressure_warmstart & compressed, pressure * (dt * dt), 0.0)
    initial_error = _active_mean(params, jnp.maximum(density_adv - 1.0, 0.0) * params.density0, active)
    actual_error = jnp.where(iterations > 0, avg_error, initial_error)
    residual = actual_error
    return velocities, pressure_accel, pressure, pressure_rho2, density_adv, iterations, residual, actual_error
