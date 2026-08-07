"""Shared single-fluid SPH stages, corresponding to SPlisHSPlasH TimeStep."""

from __future__ import annotations

import jax

from ...search.compact_nsearch import target_name
from .ffi import (
    ROW_MAJOR_BATCH_MATRIX,
    ROW_MAJOR_DT,
    ROW_MAJOR_SCALAR,
    ROW_MAJOR_VEC,
    ffi_call,
)


def perform_neighborhood_search(*, positions, active, boundary_positions, diag_aval,
                                cache_id, support_radius, active_count, boundary_mode):
    dtype = positions.dtype
    return ffi_call(
        target_name("hagelslag_search_update", dtype), diag_aval,
        positions, active, boundary_positions, dtype=dtype,
        attrs={"cache_id": cache_id, "support_radius": support_radius,
               "active_count": active_count, "boundary_mode": boundary_mode},
        has_side_effect=True,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC),
        output_layouts=ROW_MAJOR_SCALAR,
    )


def compute_nonpressure_forces(
    params, *, positions, velocities, densities, volumes, active,
    boundary_positions, boundary_volumes, boundary_velocities,
    body_positions, body_angular_velocities, body_inv_mass,
    body_world_inertia_inverse, body_dynamic, vec_aval, body_vec_aval,
    diag_aval, cache_id, support_radius, density0, active_count,
    boundary_mode, body_count,
):
    dtype = positions.dtype
    return ffi_call(
        target_name("hagelslag_nonpressure_forces", dtype),
        (vec_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions, velocities, densities, volumes, active,
        boundary_positions, boundary_volumes, boundary_velocities,
        body_positions, body_angular_velocities, body_inv_mass,
        body_world_inertia_inverse, body_dynamic,
        dtype=dtype,
        attrs={
            "cache_id": cache_id, "support_radius": support_radius,
            "density0": density0, "active_count": active_count,
            "boundary_mode": boundary_mode, "boundary_body_count": body_count,
            "viscosity": float(params.viscosity),
            "boundary_viscosity": float(params.boundary_viscosity),
            "viscosity_method": int(params.viscosity_method),
            "gravity_x": float(params.gravity[0]),
            "gravity_y": float(params.gravity[1]),
            "gravity_z": float(params.gravity[2]), "sim2d": int(params.sim2d),
        },
        has_side_effect=True,
        input_layouts=(
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
            ROW_MAJOR_SCALAR, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC,
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
            ROW_MAJOR_BATCH_MATRIX, ROW_MAJOR_SCALAR,
        ),
        output_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR),
    )


def update_cfl(
    params, *, velocities, accelerations, active, body_velocities,
    body_angular_velocities, body_dynamic, body_max_distance, dt,
    dt_aval, diag_aval, active_count,
):
    dtype = velocities.dtype
    return ffi_call(
        target_name("hagelslag_cfl_update", dtype), (dt_aval, diag_aval),
        velocities, accelerations, active, body_velocities,
        body_angular_velocities, body_dynamic, body_max_distance, dt,
        dtype=dtype,
        attrs={
            "active_count": active_count,
            "particle_diameter": float(params.particle_diameter),
            "cfl_factor": float(params.cfl_factor),
            "dt_min": float(params.cfl_min_time_step_size),
            "dt_max": float(params.cfl_max_time_step_size),
        },
        has_side_effect=False,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_DT),
        output_layouts=(ROW_MAJOR_DT, ROW_MAJOR_SCALAR),
    )


def integrate_particles(
    params, *, positions, velocities, densities, volumes, method_state,
    active, dt, step_index, vec_aval, scal_aval, bool_aval, diag_aval,
    cache_id, support_radius, active_count, sort_interval,
):
    """Integrate and reorder particles plus two solver-owned scalar fields.

    SPlisHSPlasH's Simulation owns this stage and asks each time-step method to
    sort its method data. The two scalar fields are opaque here; DFSPH supplies
    pressure and divergence warm-start state.
    """
    dtype = positions.dtype
    state_a, state_b = method_state
    return ffi_call(
        target_name("hagelslag_integrate_emit_sort", dtype),
        (vec_aval, vec_aval, scal_aval, scal_aval, scal_aval, scal_aval,
         bool_aval, diag_aval),
        positions, velocities, densities, volumes, state_a, state_b, active,
        dt, step_index, dtype=dtype,
        attrs={
            "cache_id": cache_id, "support_radius": support_radius,
            "active_count": active_count, "sort_interval": int(sort_interval),
            "sim2d": int(params.sim2d),
        },
        has_side_effect=True,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_DT, ROW_MAJOR_DT),
        output_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                        ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                        ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR),
        input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6},
    )
