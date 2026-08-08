"""DFSPH-specific factor, divergence and pressure pipeline.

Shared simulation, boundary, force, CFL and integration stages are composed
from the SPH and boundary packages, mirroring SPlisHSPlasH's TimeStep split.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...boundaries.boundary_step import (
    BenderBoundaryMapPlan,
    boundary_handling_method,
    boundary_point_velocities,
    compute_boundary_state,
    compute_world_inertia_inverse,
    get_bender_boundary_bodies,
    integrate_rigid_bodies,
)
from ...search.compact_nsearch import target_name
from ..sph.ffi import (
    DIAGNOSTIC_SIZE,
    ROW_MAJOR_BATCH_MATRIX,
    ROW_MAJOR_DT,
    ROW_MAJOR_SCALAR,
    ROW_MAJOR_VEC,
    ffi_call,
)
from .params import DFSPHParameters
from .projection import compute_density_and_factor, solve_divergence, solve_pressure
from ..sph.time_step import (
    compute_nonpressure_forces,
    integrate_particles,
    update_cfl,
    perform_neighborhood_search,
)


_DIAGNOSTIC_SIZE = DIAGNOSTIC_SIZE
_ROW_MAJOR_VEC = ROW_MAJOR_VEC
_ROW_MAJOR_BATCH_MATRIX = ROW_MAJOR_BATCH_MATRIX
_ROW_MAJOR_SCALAR = ROW_MAJOR_SCALAR
_ROW_MAJOR_DT = ROW_MAJOR_DT
_ffi_call = ffi_call
def step(
    params: DFSPHParameters,
    *,
    positions: jax.Array,
    velocities: jax.Array,
    densities: jax.Array,
    volumes: jax.Array,
    active: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    factor_workspace: jax.Array,
    dt: jax.Array,
    step_index: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    contact_plan=None,
    boundary_plan=None,
    sort_interval: int = 0,
) -> tuple[jax.Array, ...]:
    n = int(positions.shape[0])
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    dtype = positions.dtype
    boundary_mode = boundary_handling_method(params)
    body_count = int(body_positions.shape[0])
    rigid_bodies = get_bender_boundary_bodies(params)
    if rigid_bodies:
        body_inv_mass = jnp.asarray(
            [1.0 / float(body.rigid_body.mass) if body.rigid_body.dynamic else 0.0 for body in rigid_bodies],
            dtype=dtype,
        )
        body_dynamic = jnp.asarray([body.rigid_body.dynamic for body in rigid_bodies], dtype=jnp.bool_)
        body_world_inertia_inverse = jnp.stack(
            [
                compute_world_inertia_inverse(
                    jnp.asarray(body.rigid_body.body_inertia_inverse, dtype=dtype), body_rotations[index]
                )
                for index, body in enumerate(rigid_bodies)
            ],
            axis=0,
        )
    else:
        body_inv_mass = jnp.zeros((body_count,), dtype=dtype)
        body_dynamic = jnp.zeros((body_count,), dtype=jnp.bool_)
        body_world_inertia_inverse = jnp.zeros((body_count, 3, 3), dtype=dtype)
    if rigid_bodies:
        body_max_distance = jnp.stack(
            [jnp.linalg.norm(0.5 * (body.box_max - body.box_min)) for body in rigid_bodies]
        )
    else:
        body_max_distance = jnp.zeros((body_count,), dtype=dtype)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    scal_aval = jax.ShapeDtypeStruct((n,), dtype)
    bool_aval = jax.ShapeDtypeStruct((n,), jnp.bool_)
    dt_aval = jax.ShapeDtypeStruct((), dtype)
    body_vec_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    positions, velocities, boundary_positions, boundary_volumes, boundary_velocities, boundary_diag = compute_boundary_state(
        params,
        boundary_plan,
        positions,
        velocities,
        active,
        boundary_positions,
        boundary_volumes,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        dtype=dtype,
        diag_aval=diag_aval,
    )

    search_diag = perform_neighborhood_search(
        positions=positions, active=active, boundary_positions=boundary_positions,
        diag_aval=diag_aval, cache_id=cache_id, support_radius=support_radius,
        active_count=active_count, boundary_mode=boundary_mode,
    )
    densities, factors, neighbor_counts, _, density_diag = compute_density_and_factor(
        params, positions=positions, volumes=volumes, active=active,
        boundary_positions=boundary_positions, boundary_volumes=boundary_volumes,
        search_token=search_diag, densities_workspace=densities,
        factor_workspace=factor_workspace, scal_aval=scal_aval, diag_aval=diag_aval,
        cache_id=cache_id, support_radius=support_radius, density0=density0,
        active_count=active_count, boundary_mode=boundary_mode, body_count=body_count,
    )

    velocities_div, pressure_rho2_v, body_force_div, body_torque_div, div_diag = solve_divergence(
        params, positions=positions, velocities=velocities, volumes=volumes,
        active=active, boundary_positions=boundary_positions,
        boundary_volumes=boundary_volumes, boundary_velocities=boundary_velocities,
        body_positions=body_positions, body_inv_mass=body_inv_mass,
        body_world_inertia_inverse=body_world_inertia_inverse,
        body_dynamic=body_dynamic, factors=factors, pressure_previous=pressure_rho2_v,
        neighbor_counts=neighbor_counts, dt=dt, vec_aval=vec_aval,
        scal_aval=scal_aval, body_vec_aval=body_vec_aval, diag_aval=diag_aval,
        cache_id=cache_id, support_radius=support_radius, density0=density0,
        active_count=active_count, boundary_mode=boundary_mode, body_count=body_count,
    )

    dynamic_mask = body_dynamic[:, None].astype(dtype)
    body_velocities_div = body_velocities + dynamic_mask * dt * body_inv_mass[:, None] * body_force_div
    body_angular_velocities_div = body_angular_velocities + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque_div
    )
    if params.use_bender_boundary:
        boundary_velocities_div = boundary_point_velocities(
            boundary_positions, body_positions, body_velocities_div,
            body_angular_velocities_div, body_count,
        )
    else:
        boundary_velocities_div = boundary_velocities
    accelerations, body_force_np, body_torque_np, force_diag = compute_nonpressure_forces(
        params, positions=positions, velocities=velocities_div, densities=densities,
        volumes=volumes, active=active, boundary_positions=boundary_positions,
        boundary_volumes=boundary_volumes, boundary_velocities=boundary_velocities_div,
        body_positions=body_positions, body_angular_velocities=body_angular_velocities_div,
        body_inv_mass=body_inv_mass, body_world_inertia_inverse=body_world_inertia_inverse,
        body_dynamic=body_dynamic, vec_aval=vec_aval, body_vec_aval=body_vec_aval,
        diag_aval=diag_aval, cache_id=cache_id, support_radius=support_radius,
        density0=density0, active_count=active_count, boundary_mode=boundary_mode,
        body_count=body_count,
    )

    dt_next, cfl_diag = update_cfl(
        params, velocities=velocities_div, accelerations=accelerations,
        active=active, body_velocities=body_velocities_div,
        body_angular_velocities=body_angular_velocities_div,
        body_dynamic=body_dynamic, body_max_distance=body_max_distance, dt=dt,
        dt_aval=dt_aval, diag_aval=diag_aval, active_count=active_count,
    )

    body_velocities_free = body_velocities_div + dynamic_mask * dt * (
        jnp.asarray(params.gravity, dtype=dtype)[None, :]
        + body_inv_mass[:, None] * body_force_np
    )
    body_angular_velocities_free = body_angular_velocities_div + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque_np
    )
    if params.use_bender_boundary:
        boundary_velocities_pressure = boundary_point_velocities(
            boundary_positions, body_positions, body_velocities_free,
            body_angular_velocities_free, body_count,
        )
    else:
        boundary_velocities_pressure = boundary_velocities
    velocities_adv = velocities_div + dt * accelerations
    velocities_pressure, pressure_rho2, body_force_p, body_torque_p, pressure_diag = solve_pressure(
        params, positions=positions, velocities=velocities_adv, densities=densities,
        volumes=volumes, active=active, boundary_positions=boundary_positions,
        boundary_volumes=boundary_volumes,
        boundary_velocities=boundary_velocities_pressure,
        body_positions=body_positions, body_inv_mass=body_inv_mass,
        body_world_inertia_inverse=body_world_inertia_inverse,
        body_dynamic=body_dynamic, factors=factors, pressure_previous=pressure_rho2,
        dt=dt, vec_aval=vec_aval, scal_aval=scal_aval,
        body_vec_aval=body_vec_aval, diag_aval=diag_aval, cache_id=cache_id,
        support_radius=support_radius, density0=density0,
        active_count=active_count, boundary_mode=boundary_mode, body_count=body_count,
    )

    # Advance rigid velocities with the equal-and-opposite interface reaction.
    body_force = body_force_p
    body_torque = body_torque_p
    velocities_for_integrate = velocities_pressure
    body_velocities = body_velocities_free + dynamic_mask * dt * body_inv_mass[:, None] * body_force
    body_angular_velocities = body_angular_velocities_free + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque
    )
    (
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        static_diag,
    ) = integrate_rigid_bodies(
        params,
        contact_plan,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        body_world_inertia_inverse,
        body_inv_mass,
        dt,
        dtype=dtype,
        diag_aval=diag_aval,
    )

    (
        positions,
        velocities,
        densities,
        volumes,
        pressure_rho2,
        pressure_rho2_v,
        active,
        sort_diag,
    ) = integrate_particles(
        params, positions=positions, velocities=velocities_for_integrate,
        densities=densities, volumes=volumes,
        method_state=(pressure_rho2, pressure_rho2_v), active=active, dt=dt,
        step_index=step_index, vec_aval=vec_aval, scal_aval=scal_aval,
        bool_aval=bool_aval, diag_aval=diag_aval, cache_id=cache_id,
        support_radius=support_radius, active_count=active_count,
        sort_interval=sort_interval,
    )

    diagnostics = boundary_diag + search_diag + density_diag + div_diag + force_diag + cfl_diag + pressure_diag + sort_diag + static_diag
    # The CFL pass already performs the reference maximum-velocity reduction.
    # Reuse it instead of launching a second full-particle JAX reduction.
    diagnostics = diagnostics.at[13].set(cfl_diag[7])
    return (
        positions,
        velocities,
        densities,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factors,
        dt_next,
        step_index + jnp.asarray(1, dtype=jnp.int32),
        diagnostics,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    )


def create_compiled_time_step(
    params: DFSPHParameters, *, contact_plan=None, boundary_plan=None, sort_interval: int = 0
):
    def fn(
        positions,
        velocities,
        densities,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factor_workspace,
        dt,
        step_index,
        boundary_positions,
        boundary_volumes,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    ):
        return step(
            params,
            positions=positions,
            velocities=velocities,
            densities=densities,
            volumes=volumes,
            active=active,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
            factor_workspace=factor_workspace,
            dt=dt,
            step_index=step_index,
            boundary_positions=boundary_positions,
            boundary_volumes=boundary_volumes,
            body_positions=body_positions,
            body_rotations=body_rotations,
            body_velocities=body_velocities,
            body_angular_velocities=body_angular_velocities,
            contact_plan=contact_plan,
            boundary_plan=boundary_plan,
            sort_interval=sort_interval,
        )

    return jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7))


def create_compiled_density_evaluation(params: DFSPHParameters, *, boundary_plan=None):
    particle_capacity = int(params.particle_count)
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    boundary_mode = boundary_handling_method(params)
    body_count = max(len(get_bender_boundary_bodies(params)), 1)

    def fn(
        positions: jax.Array,
        velocities: jax.Array,
        volumes: jax.Array,
        active: jax.Array,
        boundary_positions: jax.Array,
        boundary_volumes: jax.Array,
        body_positions: jax.Array,
        body_rotations: jax.Array,
        body_velocities: jax.Array,
        body_angular_velocities: jax.Array,
        densities_workspace: jax.Array,
        factors_workspace: jax.Array,
    ):
        dtype = positions.dtype
        diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
        scal_aval = jax.ShapeDtypeStruct((particle_capacity,), dtype)
        positions, _velocities_now, boundary_positions_now, boundary_volumes_now, _, boundary_diag = compute_boundary_state(
            params,
            boundary_plan,
            positions,
            velocities,
            active,
            boundary_positions,
            boundary_volumes,
            body_positions,
            body_rotations,
            body_velocities,
            body_angular_velocities,
            dtype=dtype,
            diag_aval=diag_aval,
        )

        search_diag = perform_neighborhood_search(
            positions=positions, active=active,
            boundary_positions=boundary_positions_now, diag_aval=diag_aval,
            cache_id=cache_id, support_radius=support_radius,
            active_count=active_count, boundary_mode=boundary_mode,
        )
        densities, factors, neighbor_counts, boundary_kernel_sum, density_diag = compute_density_and_factor(
            params, positions=positions, volumes=volumes, active=active,
            boundary_positions=boundary_positions_now,
            boundary_volumes=boundary_volumes_now, search_token=search_diag,
            densities_workspace=densities_workspace,
            factor_workspace=factors_workspace, scal_aval=scal_aval,
            diag_aval=diag_aval, cache_id=cache_id,
            support_radius=support_radius, density0=density0,
            active_count=active_count, boundary_mode=boundary_mode,
            body_count=body_count,
        )
        return densities, factors, neighbor_counts, boundary_kernel_sum, boundary_diag + search_diag + density_diag

    return jax.jit(fn, donate_argnums=(10, 11))
