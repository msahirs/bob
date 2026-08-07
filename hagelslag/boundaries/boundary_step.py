from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import jax.numpy as jnp

from .boundary_model_bender2019 import (
    Bender2019RuntimeData,
    bender_bodies,
)
from .rigid_body import integrate_kinematics_batch
from .rigid_contact_ffi import solve_native_rigid_contacts
from ..search.compact_nsearch import target_name
from ..solvers.sph.ffi import (
    DIAGNOSTIC_SIZE,
    ROW_MAJOR_MAP_CELLS,
    ROW_MAJOR_SCALAR,
    ROW_MAJOR_VEC,
    ffi_call,
)


class BoundaryParameters(Protocol):
    bender: object
    use_bender_boundary: bool
    active_count: int
    bender_constraint_tolerance: float
    bender_constraint_max_iterations: int


def boundary_handling_method(params: BoundaryParameters) -> int:
    return 1 if params.use_bender_boundary else 0


def get_bender_boundary_bodies(params: BoundaryParameters) -> tuple[Bender2019RuntimeData, ...]:
    """Normalizes params.bender (single runtime data or a boundary set) to a tuple."""
    return bender_bodies(params.bender)


@dataclass(frozen=True, slots=True)
class BenderBoundaryMapPlan:
    """Static, per-scene volume-map buffers for the batched Bender boundary
    update, concatenated once with per-body offsets.  Built in ``__init__`` and
    captured in the step closure so no map data is re-materialized or copied
    inside the jitted step -- only the per-step body kinematics vary."""

    body_count: int
    box_min: jax.Array
    box_max: jax.Array
    map_domain_min: jax.Array
    map_domain_max: jax.Array
    map_resolution: jax.Array
    map_cell_size: jax.Array
    map_inv_cell_size: jax.Array
    map_cell_offsets: jax.Array
    map_cells: jax.Array
    node_offsets: jax.Array
    signed_distance_nodes: jax.Array
    volume_nodes: jax.Array
    support_radius: jax.Array
    particle_radius: jax.Array
    map_thickness: jax.Array
    solid_inside: jax.Array
    closed_faces: jax.Array


def build_bender_boundary_map_plan(
    bodies: tuple[Bender2019RuntimeData, ...], dtype
) -> BenderBoundaryMapPlan:
    """Concatenate every body's ragged volume-map buffers with offsets, once."""
    int32 = jnp.int32
    map_cell_offsets = [0]
    node_offsets = [0]
    cells_parts: list[jax.Array] = []
    sdf_parts: list[jax.Array] = []
    vol_parts: list[jax.Array] = []
    for body in bodies:
        cells = jnp.asarray(body.map_cells, dtype=int32)
        sdf = jnp.asarray(body.signed_distance_nodes, dtype=dtype)
        vol = jnp.asarray(body.boundary_volume_nodes, dtype=dtype)
        cells_parts.append(cells)
        sdf_parts.append(sdf)
        vol_parts.append(vol)
        map_cell_offsets.append(map_cell_offsets[-1] + cells.shape[0])
        node_offsets.append(node_offsets[-1] + sdf.shape[0])

    real3 = lambda attr: jnp.stack([jnp.asarray(getattr(b, attr), dtype=dtype) for b in bodies])
    return BenderBoundaryMapPlan(
        body_count=len(bodies),
        box_min=real3("box_min"),
        box_max=real3("box_max"),
        map_domain_min=real3("map_domain_min"),
        map_domain_max=real3("map_domain_max"),
        map_resolution=jnp.stack([jnp.asarray(b.map_resolution, dtype=int32) for b in bodies]),
        map_cell_size=real3("map_cell_size"),
        map_inv_cell_size=real3("map_inv_cell_size"),
        map_cell_offsets=jnp.asarray(map_cell_offsets, dtype=int32),
        map_cells=cells_parts[0] if len(cells_parts) == 1 else jnp.concatenate(cells_parts, axis=0),
        node_offsets=jnp.asarray(node_offsets, dtype=int32),
        signed_distance_nodes=sdf_parts[0] if len(sdf_parts) == 1 else jnp.concatenate(sdf_parts, axis=0),
        volume_nodes=vol_parts[0] if len(vol_parts) == 1 else jnp.concatenate(vol_parts, axis=0),
        support_radius=jnp.asarray([float(b.support_radius) for b in bodies], dtype=dtype),
        particle_radius=jnp.asarray([float(b.particle_radius) for b in bodies], dtype=dtype),
        map_thickness=jnp.asarray([float(b.map_thickness) for b in bodies], dtype=dtype),
        solid_inside=jnp.asarray([int(bool(b.solid_inside)) for b in bodies], dtype=int32),
        closed_faces=jnp.asarray(
            [[int(bool(f)) for f in b.closed_faces] for b in bodies], dtype=int32
        ),
    )


def compute_volume_and_boundary_x(
    plan: BenderBoundaryMapPlan,
    positions: jax.Array,
    velocities: jax.Array,
    active: jax.Array,
    active_count: int,
    *,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    dtype,
    diag_aval,
) -> tuple[jax.Array, ...]:
    """Batched Bender boundary update: all bodies in one native call, driven by
    the pre-built static ``plan``.  Only the per-step body kinematics enter the
    graph; the volume-map buffers are captured constants.  Outputs are the
    body-major ``[B*N, .]`` boundary buffers the fluid kernels index, plus the
    (shared) copied-through fluid positions/velocities.
    """
    body_count = plan.body_count
    n = positions.shape[0]
    vec_aval = jax.ShapeDtypeStruct((body_count * n, 3), dtype)
    scal_aval = jax.ShapeDtypeStruct((body_count * n,), dtype)
    fluid_vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    return ffi_call(
        target_name("hagelslag_bender_boundary_update_all", dtype),
        (
            fluid_vec_aval,   # positions_out
            fluid_vec_aval,   # velocities_out
            vec_aval,         # boundary_positions
            scal_aval,        # boundary_volumes
            vec_aval,         # boundary_velocities
            diag_aval,
        ),
        positions,
        velocities,
        active,
        body_positions,
        body_rotations.reshape((body_count, 9)),
        body_velocities,
        body_angular_velocities,
        plan.box_min,
        plan.box_max,
        plan.map_domain_min,
        plan.map_domain_max,
        plan.map_resolution,
        plan.map_cell_size,
        plan.map_inv_cell_size,
        plan.map_cell_offsets,
        plan.map_cells,
        plan.node_offsets,
        plan.signed_distance_nodes,
        plan.volume_nodes,
        plan.support_radius,
        plan.particle_radius,
        plan.map_thickness,
        plan.solid_inside,
        plan.closed_faces,
        dtype=dtype,
        attrs={"active_count": int(active_count)},
        has_side_effect=False,
        input_layouts=(
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC,
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC,
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
            ROW_MAJOR_MAP_CELLS, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
            ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR,
            ROW_MAJOR_SCALAR, ROW_MAJOR_SCALAR, ROW_MAJOR_VEC,
        ),
        output_layouts=(
            ROW_MAJOR_VEC, ROW_MAJOR_VEC, ROW_MAJOR_VEC,
            ROW_MAJOR_SCALAR, ROW_MAJOR_VEC, ROW_MAJOR_SCALAR,
        ),
        input_output_aliases={0: 0, 1: 1},
    )


def compute_boundary_state(
    params: BoundaryParameters,
    boundary_plan: "BenderBoundaryMapPlan | None",
    positions: jax.Array,
    velocities: jax.Array,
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Computes the per-body boundary contact points and volumes.

    Also returns the unchanged fluid positions/velocities. Bodies are visited
    in order over the same fluid particle state.

    Returns stacked [B*N, .] buffers laid out body-major so the native solve can
    index body b, particle i at slot b*N + i. For the static (Akinci) path the
    externally supplied boundary particle buffers are returned unchanged.
    """
    if not params.use_bender_boundary:
        return (
            positions,
            velocities,
            boundary_positions,
            boundary_volumes,
            jnp.zeros(boundary_positions.shape, dtype=dtype),
            jnp.zeros((DIAGNOSTIC_SIZE,), dtype=dtype),
        )
    (
        positions,
        velocities,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        diag_total,
    ) = compute_volume_and_boundary_x(
        boundary_plan,
        positions,
        velocities,
        active,
        int(params.active_count),
        body_positions=body_positions,
        body_rotations=body_rotations,
        body_velocities=body_velocities,
        body_angular_velocities=body_angular_velocities,
        dtype=dtype,
        diag_aval=diag_aval,
    )
    return positions, velocities, boundary_positions, boundary_volumes, boundary_velocities, diag_total


def boundary_point_velocities(
    boundary_positions: jax.Array,
    body_positions: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_count: int,
) -> jax.Array:
    """Evaluate rigid point velocity once for reuse by one complete solve."""
    samples_per_body = boundary_positions.shape[0] // body_count
    body_position = jnp.repeat(body_positions, samples_per_body, axis=0)
    body_velocity = jnp.repeat(body_velocities, samples_per_body, axis=0)
    body_angular = jnp.repeat(body_angular_velocities, samples_per_body, axis=0)
    return body_velocity + jnp.cross(body_angular, boundary_positions - body_position)


def compute_world_inertia_inverse(body_inertia_inverse: jax.Array, rotation: jax.Array) -> jax.Array:
    """World-frame inverse inertia for local-to-world rotation ``R``."""
    return rotation @ body_inertia_inverse @ rotation.T


def integrate_rigid_bodies(
    params: BoundaryParameters,
    contact_plan,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_world_inertia_inverse: jax.Array,
    body_inv_mass: jax.Array,
    dt: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Resolves all body/container contacts with the shared native
    generator+solver, then integrates all poses.  This is the same
    ``SolveNativeRigidContacts`` path the rigid-only stepper uses; no contact
    rows are assembled in JAX."""
    bodies = get_bender_boundary_bodies(params)
    if contact_plan is None or not any(body.rigid_body.dynamic for body in bodies):
        zero_diag = jnp.zeros((DIAGNOSTIC_SIZE,), dtype=dtype)
        return body_positions, body_rotations, body_velocities, body_angular_velocities, zero_diag

    body_velocities, body_angular_velocities, static_diag = solve_native_rigid_contacts(
        contact_plan,
        body_inv_mass,
        body_world_inertia_inverse,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        dt,
        tolerance=float(params.bender_constraint_tolerance),
        max_iterations=int(params.bender_constraint_max_iterations),
    )
    dynamic = jnp.asarray([body.rigid_body.dynamic for body in bodies], dtype=jnp.bool_)
    body_positions, body_rotations = integrate_kinematics_batch(
        body_positions, body_rotations, body_velocities, body_angular_velocities, dynamic, dt
    )
    return body_positions, body_rotations, body_velocities, body_angular_velocities, static_diag
