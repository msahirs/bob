"""DFSPH-only factor, divergence and constant-density pressure stages."""

from __future__ import annotations

from ...search.compact_nsearch import target_name
from ..sph.ffi import (
    ROW_MAJOR_BATCH_MATRIX,
    ROW_MAJOR_DT,
    ROW_MAJOR_SCALAR,
    ROW_MAJOR_VEC,
    ffi_call,
)


def compute_density_and_factor(
    params, *, positions, volumes, active, boundary_positions,
    boundary_volumes, search_token, densities_workspace, factor_workspace,
    scal_aval, diag_aval, cache_id, support_radius, density0, active_count,
    boundary_mode, body_count,
):
    dtype = positions.dtype
    return ffi_call(
        target_name("hagelslag_dfsph_density_factor", dtype),
        (scal_aval, scal_aval, scal_aval, scal_aval, diag_aval),
        positions, volumes, active, boundary_positions, boundary_volumes,
        search_token, densities_workspace, factor_workspace, dtype=dtype,
        attrs={
            "cache_id": cache_id, "support_radius": support_radius,
            "density0": density0, "active_count": active_count,
            "boundary_mode": boundary_mode, "boundary_body_count": body_count,
            "sim2d": int(params.sim2d),
        },
        has_side_effect=True,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR),
        output_layouts=(ROW_MAJOR_SCALAR,) * 5,
        input_output_aliases={6: 0, 7: 1},
    )


def solve_divergence(
    params, *, positions, velocities, volumes, active, boundary_positions,
    boundary_volumes, boundary_velocities, body_positions, body_inv_mass,
    body_world_inertia_inverse, body_dynamic, factors, pressure_previous,
    neighbor_counts, dt, vec_aval, scal_aval, body_vec_aval, diag_aval,
    cache_id, support_radius, density0, active_count, boundary_mode, body_count,
):
    dtype = positions.dtype
    return ffi_call(
        target_name("hagelslag_dfsph_divergence_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions, velocities, volumes, active, boundary_positions,
        boundary_volumes, boundary_velocities, body_positions, body_inv_mass,
        body_world_inertia_inverse, body_dynamic, factors, pressure_previous,
        neighbor_counts, dt, dtype=dtype,
        attrs={
            "cache_id": cache_id, "support_radius": support_radius,
            "density0": density0, "active_count": active_count,
            "boundary_mode": boundary_mode, "boundary_body_count": body_count,
            "max_iterations": int(params.max_divergence_iterations),
            "min_iterations": int(params.min_divergence_iterations),
            "max_error_percent": float(params.max_divergence_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_divergence_warmstart)),
            "sim2d": int(params.sim2d),
        },
        has_side_effect=True,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_BATCH_MATRIX, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_DT),
        output_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC,
                        ROW_MAJOR_VEC, ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 12: 1},
    )


def solve_pressure(
    params, *, positions, velocities, densities, volumes, active,
    boundary_positions, boundary_volumes, boundary_velocities, body_positions,
    body_inv_mass, body_world_inertia_inverse, body_dynamic, factors,
    pressure_previous, dt, vec_aval, scal_aval, body_vec_aval, diag_aval,
    cache_id, support_radius, density0, active_count, boundary_mode, body_count,
):
    dtype = positions.dtype
    return ffi_call(
        target_name("hagelslag_dfsph_pressure_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions, velocities, densities, volumes, active, boundary_positions,
        boundary_volumes, boundary_velocities, body_positions, body_inv_mass,
        body_world_inertia_inverse, body_dynamic, factors, pressure_previous,
        dt, dtype=dtype,
        attrs={
            "cache_id": cache_id, "support_radius": support_radius,
            "density0": density0, "active_count": active_count,
            "boundary_mode": boundary_mode, "boundary_body_count": body_count,
            "max_iterations": int(params.max_pressure_iterations),
            "min_iterations": int(params.min_pressure_iterations),
            "max_error_percent": float(params.max_density_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_pressure_warmstart)),
            "sim2d": int(params.sim2d),
        },
        has_side_effect=True,
        input_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_VEC, ROW_MAJOR_VEC,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_BATCH_MATRIX,
                       ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
                       ROW_MAJOR_DT),
        output_layouts=(ROW_MAJOR_VEC, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC,
                        ROW_MAJOR_VEC, ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 13: 1},
    )
