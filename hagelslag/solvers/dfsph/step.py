from __future__ import annotations

import jax
import jax.numpy as jnp

from ...boundaries.bender2019 import Bender2019RuntimeData
from ...boundaries.bender2019 import bender_bodies as _bender_bodies_of
from ...boundaries.rigid_body import RigidBodyState, resolve_containment_from_sdf
from ...search.jax_compact import register_ffi_targets, target_name
from .params import DFSPHParameters


_DIAGNOSTIC_SIZE = 32
_ROW_MAJOR_VEC = (0, 1)
_ROW_MAJOR_SCALAR = (0,)
_ROW_MAJOR_DT = ()
_ROW_MAJOR_MAP_CELLS = (0, 1)


def _boundary_mode(params: DFSPHParameters) -> int:
    return 1 if params.use_bender_boundary else 0


def bender_bodies(params: DFSPHParameters) -> tuple[Bender2019RuntimeData, ...]:
    """Normalizes params.bender (single runtime data or a boundary set) to a tuple."""
    return _bender_bodies_of(params.bender)


def _boundary_update_one(
    body: Bender2019RuntimeData,
    positions: jax.Array,
    active: jax.Array,
    active_count: int,
    *,
    position: jax.Array,
    rotation: jax.Array,
    velocity: jax.Array,
    angular_velocity: jax.Array,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Runs the single-body Bender boundary update. Rigid kinematics are supplied
    explicitly (from the carry) so a moving body uses its current pose."""
    return _ffi_call(
        target_name("hagelslag_bender_boundary_update", dtype),
        (
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct((positions.shape[0],), dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            diag_aval,
        ),
        positions,
        active,
        position,
        rotation,
        velocity,
        angular_velocity,
        body.box_min,
        body.box_max,
        body.map_domain_min,
        body.map_domain_max,
        body.map_resolution,
        body.map_cell_size,
        body.map_inv_cell_size,
        body.map_cells,
        body.signed_distance_nodes,
        body.boundary_volume_nodes,
        dtype=dtype,
        attrs={
            "active_count": int(active_count),
            "support_radius": float(body.support_radius),
            "particle_radius": float(body.particle_radius),
            "map_thickness": float(body.map_thickness),
            "solid_inside": int(bool(body.solid_inside)),
            "closed_face_0": int(bool(body.closed_faces[0])),
            "closed_face_1": int(bool(body.closed_faces[1])),
            "closed_face_2": int(bool(body.closed_faces[2])),
            "closed_face_3": int(bool(body.closed_faces[3])),
            "closed_face_4": int(bool(body.closed_faces[4])),
            "closed_face_5": int(bool(body.closed_faces[5])),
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


def _boundary_buffers(
    params: DFSPHParameters,
    positions: jax.Array,
    active: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Computes the per-body boundary contact points/volumes/velocities.

    Returns stacked [B*N, .] buffers laid out body-major so the native solve can
    index body b, particle i at slot b*N + i. For the static (Akinci) path the
    externally supplied boundary particle buffers are returned unchanged.
    """
    if not params.use_bender_boundary:
        return (
            boundary_positions,
            boundary_volumes,
            jnp.zeros(boundary_positions.shape, dtype=dtype),
            jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype),
        )
    bodies = bender_bodies(params)
    positions_list: list[jax.Array] = []
    volumes_list: list[jax.Array] = []
    velocities_list: list[jax.Array] = []
    diag_total = jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype)
    for b, body in enumerate(bodies):
        pos_b, vol_b, vel_b, diag_b = _boundary_update_one(
            body,
            positions,
            active,
            int(params.active_count),
            position=body_positions[b],
            rotation=body_rotations[b],
            velocity=body_velocities[b],
            angular_velocity=body_angular_velocities[b],
            dtype=dtype,
            diag_aval=diag_aval,
        )
        positions_list.append(pos_b)
        volumes_list.append(vol_b)
        velocities_list.append(vel_b)
        diag_total = diag_total + diag_b
    boundary_positions = jnp.concatenate(positions_list, axis=0)
    boundary_volumes = jnp.concatenate(volumes_list, axis=0)
    boundary_velocities = jnp.concatenate(velocities_list, axis=0)
    return boundary_positions, boundary_volumes, boundary_velocities, diag_total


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


def _integrate_rigid_bodies(
    params: DFSPHParameters,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_force: jax.Array,
    body_torque: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advances each dynamic Bender body one step: applies the fluid reaction
    force+torque impulse, gravity, container-wall contact, then integrates pose.
    Static bodies are returned unchanged. Mirrors the SPlisHSPlasH rigid body
    update (reaction force from the pressure solve + external gravity)."""
    bodies = bender_bodies(params)
    # No dynamic body (e.g. static container only) -> nothing to integrate.
    if not any(body.rigid_body.dynamic for body in bodies):
        return body_positions, body_rotations, body_velocities, body_angular_velocities

    dtype = body_positions.dtype
    gravity = jnp.asarray(params.gravity, dtype=dtype)
    # Body 0 is the container. Its containment check reuses the same C++
    # boundary-update FFI the fluid coupling uses (ComputeBenderBoundaryState),
    # querying the body's centre of mass as a single point.
    container = bodies[0]
    single_active = jnp.ones((1,), dtype=jnp.bool_)
    single_diag = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)

    new_positions = []
    new_rotations = []
    new_velocities = []
    new_angular = []
    for b, body in enumerate(bodies):
        rb = RigidBodyState(
            position=body_positions[b],
            rotation=body_rotations[b],
            velocity=body_velocities[b],
            angular_velocity=body_angular_velocities[b],
            mass=body.rigid_body.mass,
            body_inertia_inverse=body.rigid_body.body_inertia_inverse,
            dynamic=bool(body.rigid_body.dynamic),
        )
        if body.rigid_body.dynamic:
            # Fluid force+torque impulse (add_force/add_torque already divide by
            # mass / apply the world inertia inverse).
            rb = rb.add_force(body_force[b], dt).add_torque(body_torque[b], dt)
            # External gravity impulse on the centre of mass.
            rb = rb.with_kinematics(velocity=rb.velocity + dt * gravity)
            # Rigid contact with the container: query its boundary contact point
            # at the body centre via the real C++ FFI (same kernel the fluid
            # coupling uses), then push out along contact_point -> centre.
            half_extent = 0.5 * (jnp.asarray(body.box_max, dtype=dtype) - jnp.asarray(body.box_min, dtype=dtype))
            bounding_radius = jnp.linalg.norm(half_extent)
            contact_pos, contact_vol, _, _ = _boundary_update_one(
                container,
                rb.position[None, :],
                single_active,
                1,
                position=body_positions[0],
                rotation=body_rotations[0],
                velocity=body_velocities[0],
                angular_velocity=body_angular_velocities[0],
                dtype=dtype,
                diag_aval=single_diag,
            )
            direction = rb.position - contact_pos[0]
            distance = jnp.linalg.norm(direction)
            is_active = contact_vol[0] > 0.0
            signed_distance = jnp.where(is_active, distance, jnp.inf)
            normal = jnp.where(is_active, direction / jnp.maximum(distance, 1.0e-12), jnp.zeros_like(direction))
            rb = resolve_containment_from_sdf(rb, signed_distance, normal, bounding_radius)
            rb = rb.integrate(dt)
        new_positions.append(rb.position)
        new_rotations.append(rb.rotation)
        new_velocities.append(rb.velocity)
        new_angular.append(rb.angular_velocity)
    return (
        jnp.stack(new_positions, axis=0),
        jnp.stack(new_rotations, axis=0),
        jnp.stack(new_velocities, axis=0),
        jnp.stack(new_angular, axis=0),
    )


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
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    sort_interval: int,
) -> tuple[jax.Array, ...]:
    n = int(positions.shape[0])
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    dtype = positions.dtype
    boundary_mode = _boundary_mode(params)
    body_count = int(body_positions.shape[0])
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    scal_aval = jax.ShapeDtypeStruct((n,), dtype)
    bool_aval = jax.ShapeDtypeStruct((n,), jnp.bool_)
    dt_aval = jax.ShapeDtypeStruct((), dtype)
    body_vec_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    boundary_positions, boundary_volumes, boundary_velocities, boundary_diag = _boundary_buffers(
        params,
        positions,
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
            "boundary_body_count": body_count,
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

    velocities_div, pressure_rho2_v, body_force_div, body_torque_div, div_diag = _ffi_call(
        target_name("hagelslag_dfsph_divergence_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions,
        velocities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        body_positions,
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
            "boundary_body_count": body_count,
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
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 9: 1},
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
            "boundary_body_count": body_count,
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
    velocities_pressure, pressure_rho2, body_force_p, body_torque_p, pressure_diag = _ffi_call(
        target_name("hagelslag_dfsph_pressure_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions,
        velocities_adv,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        body_positions,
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
            "boundary_body_count": body_count,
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
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 9: 1},
    )

    # Advance rigid bodies from the total fluid reaction (divergence + pressure).
    body_force = body_force_div + body_force_p
    body_torque = body_torque_div + body_torque_p
    (
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    ) = _integrate_rigid_bodies(
        params,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        body_force,
        body_torque,
        dt,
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
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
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
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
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
            body_positions=body_positions,
            body_rotations=body_rotations,
            body_velocities=body_velocities,
            body_angular_velocities=body_angular_velocities,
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
    body_count = max(len(bender_bodies(params)), 1)

    def fn(
        positions: jax.Array,
        volumes: jax.Array,
        active: jax.Array,
        boundary_positions: jax.Array,
        boundary_volumes: jax.Array,
        body_positions: jax.Array,
        body_rotations: jax.Array,
        body_velocities: jax.Array,
        body_angular_velocities: jax.Array,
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
            body_positions,
            body_rotations,
            body_velocities,
            body_angular_velocities,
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
                "boundary_body_count": body_count,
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
