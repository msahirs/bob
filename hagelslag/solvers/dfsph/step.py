from __future__ import annotations

import jax
import jax.numpy as jnp

from ...search.jax_compact import register_ffi_targets, target_name
from .params import DFSPHParameters


_DIAGNOSTIC_SIZE = 32
_ROW_MAJOR_VEC = (0, 1)
_ROW_MAJOR_SCALAR = (0,)
_ROW_MAJOR_DT = ()
_ROW_MAJOR_MAP_CELLS = (0, 1)


def _boundary_mode(params: DFSPHParameters) -> int:
    return 1 if params.use_bender_boundary else 0


def _boundary_buffers(
    params: DFSPHParameters,
    positions: jax.Array,
    active: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    if not params.use_bender_boundary:
        return (
            boundary_positions,
            boundary_volumes,
            jnp.zeros(boundary_positions.shape, dtype=dtype),
            jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype),
        )
    bender = params.bender
    boundary_positions, boundary_volumes, boundary_velocities, boundary_diag = _ffi_call(
        target_name("hagelslag_bender_boundary_update", dtype),
        (
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct((positions.shape[0],), dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            diag_aval,
        ),
        positions,
        active,
        bender.rigid_body.position,
        bender.rigid_body.rotation,
        bender.rigid_body.velocity,
        bender.rigid_body.angular_velocity,
        bender.box_min,
        bender.box_max,
        bender.map_domain_min,
        bender.map_domain_max,
        bender.map_resolution,
        bender.map_cell_size,
        bender.map_inv_cell_size,
        bender.map_cells,
        bender.signed_distance_nodes,
        bender.boundary_volume_nodes,
        dtype=dtype,
        attrs={
            "active_count": int(params.active_count),
            "support_radius": float(bender.support_radius),
            "particle_radius": float(bender.particle_radius),
            "map_thickness": float(bender.map_thickness),
            "solid_inside": int(bool(bender.solid_inside)),
            "closed_face_0": int(bool(bender.closed_faces[0])),
            "closed_face_1": int(bool(bender.closed_faces[1])),
            "closed_face_2": int(bool(bender.closed_faces[2])),
            "closed_face_3": int(bool(bender.closed_faces[3])),
            "closed_face_4": int(bool(bender.closed_faces[4])),
            "closed_face_5": int(bool(bender.closed_faces[5])),
        },
        has_side_effect=False,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_MAP_CELLS,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
    )
    return boundary_positions, boundary_volumes, boundary_velocities, boundary_diag

def _ffi_call(
    target_name: str,
    result_shape_dtypes,
    *args,
    dtype,
    attrs: dict[str, object],
    has_side_effect: bool,
    input_layouts,
    output_layouts,
    input_output_aliases: dict[int, int] | None = None,
):
    register_ffi_targets(dtype)
    return jax.ffi.ffi_call(
        target_name,
        result_shape_dtypes,
        has_side_effect=has_side_effect,
        vmap_method="sequential",
        input_layouts=input_layouts,
        output_layouts=output_layouts,
        input_output_aliases=input_output_aliases,
    )(*args, **attrs)


def step(
    params: DFSPHParameters,
    *,
    positions: jax.Array,
    velocities: jax.Array,
    accelerations: jax.Array,
    densities: jax.Array,
    masses: jax.Array,
    volumes: jax.Array,
    active: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    factors: jax.Array,
    dt: jax.Array,
    step_index: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    sort_interval: int,
) -> tuple[jax.Array, ...]:
    n = int(positions.shape[0])
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    dtype = positions.dtype
    boundary_mode = _boundary_mode(params)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    scal_aval = jax.ShapeDtypeStruct((n,), dtype)
    bool_aval = jax.ShapeDtypeStruct((n,), jnp.bool_)
    dt_aval = jax.ShapeDtypeStruct((), dtype)
    boundary_positions, boundary_volumes, boundary_velocities, boundary_diag = _boundary_buffers(
        params,
        positions,
        active,
        boundary_positions,
        boundary_volumes,
        dtype=dtype,
        diag_aval=diag_aval,
    )

    search_diag = _ffi_call(
        target_name("hagelslag_search_update", dtype),
        diag_aval,
        positions,
        active,
        boundary_positions,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
        },
        has_side_effect=True,
        input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC),
        output_layouts=_ROW_MAJOR_SCALAR,
    )
    densities, factors, neighbor_counts, _, density_diag = _ffi_call(
        target_name("hagelslag_dfsph_density_factor", dtype),
        (scal_aval, scal_aval, scal_aval, scal_aval, diag_aval),
        positions,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        search_diag,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
        output_layouts=(
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
    )

    velocities_div, pressure_rho2_v, div_diag = _ffi_call(
        target_name("hagelslag_dfsph_divergence_solve", dtype),
        (vec_aval, scal_aval, diag_aval),
        positions,
        velocities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        factors,
        pressure_rho2_v,
        neighbor_counts,
        dt,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "max_iterations": int(params.max_divergence_iterations),
            "min_iterations": int(params.min_divergence_iterations),
            "max_error_percent": float(params.max_divergence_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_divergence_warmstart)),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 8: 1},
    )

    accelerations, force_diag = _ffi_call(
        target_name("hagelslag_nonpressure_forces", dtype),
        (vec_aval, diag_aval),
        positions,
        velocities_div,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "viscosity": float(params.viscosity),
            "boundary_viscosity": float(params.boundary_viscosity),
            "gravity_x": float(params.gravity[0]),
            "gravity_y": float(params.gravity[1]),
            "gravity_z": float(params.gravity[2]),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
    )

    dt_next, cfl_diag = _ffi_call(
        target_name("hagelslag_cfl_update", dtype),
        (dt_aval, diag_aval),
        velocities_div,
        accelerations,
        active,
        dt,
        dtype=dtype,
        attrs={
            "active_count": active_count,
            "particle_diameter": float(params.particle_diameter),
            "cfl_factor": float(params.cfl_factor),
            "dt_min": float(params.cfl_min_time_step_size),
            "dt_max": float(params.cfl_max_time_step_size),
        },
        has_side_effect=False,
        input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_DT),
        output_layouts=(_ROW_MAJOR_DT, _ROW_MAJOR_SCALAR),
    )

    velocities_adv = velocities_div + dt * accelerations
    velocities_pressure, pressure_rho2, pressure_diag = _ffi_call(
        target_name("hagelslag_dfsph_pressure_solve", dtype),
        (vec_aval, scal_aval, diag_aval),
        positions,
        velocities_adv,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        factors,
        pressure_rho2,
        dt,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "max_iterations": int(params.max_pressure_iterations),
            "min_iterations": int(params.min_pressure_iterations),
            "max_error_percent": float(params.max_density_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_pressure_warmstart)),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 8: 1},
    )

    (
        positions,
        velocities,
        densities,
        masses,
        volumes,
        factors,
        pressure_rho2,
        pressure_rho2_v,
        active,
        sort_diag,
    ) = _ffi_call(
        target_name("hagelslag_integrate_emit_sort", dtype),
        (vec_aval, vec_aval, scal_aval, scal_aval, scal_aval, scal_aval, scal_aval, scal_aval, bool_aval, diag_aval),
        positions,
        velocities_pressure,
        densities,
        masses,
        volumes,
        factors,
        pressure_rho2,
        pressure_rho2_v,
        active,
        dt,
        step_index,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "active_count": active_count,
            "sort_interval": int(sort_interval),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
        input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
    )

    diagnostics = boundary_diag + search_diag + density_diag + div_diag + force_diag + cfl_diag + pressure_diag + sort_diag
    velocity_sq = jnp.sum(velocities * velocities, axis=1)
    max_velocity = jnp.sqrt(jnp.max(jnp.where(active, velocity_sq, 0.0)))
    diagnostics = diagnostics.at[13].set(max_velocity)
    return (
        positions,
        velocities,
        accelerations,
        densities,
        masses,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factors,
        dt_next,
        step_index + jnp.asarray(1, dtype=jnp.int32),
        diagnostics,
    )


def make_step_function(params: DFSPHParameters, execution=None, *, sort_interval: int = 0):
    del execution

    def fn(
        positions,
        velocities,
        accelerations,
        densities,
        masses,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factors,
        dt,
        step_index,
        boundary_positions,
        boundary_volumes,
    ):
        return step(
            params,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            densities=densities,
            masses=masses,
            volumes=volumes,
            active=active,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
            factors=factors,
            dt=dt,
            step_index=step_index,
            boundary_positions=boundary_positions,
            boundary_volumes=boundary_volumes,
            sort_interval=sort_interval,
        )

    return jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))


def make_density_function(params: DFSPHParameters):
    n = int(params.particle_count)
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    boundary_mode = _boundary_mode(params)

    def fn(
        positions: jax.Array,
        volumes: jax.Array,
        active: jax.Array,
        boundary_positions: jax.Array,
        boundary_volumes: jax.Array,
    ):
        dtype = positions.dtype
        diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
        scal_aval = jax.ShapeDtypeStruct((n,), dtype)
        boundary_positions_now, boundary_volumes_now, _, boundary_diag = _boundary_buffers(
            params,
            positions,
            active,
            boundary_positions,
            boundary_volumes,
            dtype=dtype,
            diag_aval=diag_aval,
        )

        search_diag = _ffi_call(
            target_name("hagelslag_search_update", dtype),
            diag_aval,
            positions,
            active,
            boundary_positions_now,
            dtype=dtype,
            attrs={
                "cache_id": cache_id,
                "support_radius": support_radius,
                "active_count": active_count,
                "boundary_mode": boundary_mode,
            },
            has_side_effect=True,
            input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC),
            output_layouts=_ROW_MAJOR_SCALAR,
        )
        densities, factors, neighbor_counts, boundary_kernel_sum, density_diag = _ffi_call(
            target_name("hagelslag_dfsph_density_factor", dtype),
            (scal_aval, scal_aval, scal_aval, scal_aval, diag_aval),
            positions,
            volumes,
            active,
            boundary_positions_now,
            boundary_volumes_now,
            search_diag,
            dtype=dtype,
            attrs={
                "cache_id": cache_id,
                "support_radius": support_radius,
                "density0": density0,
                "active_count": active_count,
                "boundary_mode": boundary_mode,
            },
            has_side_effect=True,
            input_layouts=(
                _ROW_MAJOR_VEC,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_VEC,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
            ),
            output_layouts=(
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
            ),
        )
        return densities, factors, neighbor_counts, boundary_kernel_sum, boundary_diag + search_diag + density_diag

    return jax.jit(fn)
