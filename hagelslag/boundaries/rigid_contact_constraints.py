from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class RigidContactPlan:
    """Immutable, per-scene geometry and quadrature buffers for the native
    rigid contact solver.  Every field is consumed directly by the
    ``SolveNativeRigidContacts`` FFI call; contact generation itself runs in
    C++, so no JAX-side row assembly lives here."""

    geometry_kind: jax.Array
    local_bounds_min: jax.Array
    local_bounds_max: jax.Array
    closed_faces: jax.Array
    contact_points: jax.Array
    contact_weights: jax.Array
    contact_point_offsets: jax.Array
    pair_contact_points: jax.Array
    pair_contact_weights: jax.Array
    pair_contact_point_offsets: jax.Array
    map_domain_min: jax.Array
    map_domain_max: jax.Array
    map_resolution: jax.Array
    map_cell_size: jax.Array
    map_inv_cell_size: jax.Array
    map_cell_offsets: jax.Array
    map_cells: jax.Array
    signed_distance_node_offsets: jax.Array
    signed_distance_nodes: jax.Array


def build_rigid_contact_plan(
    bodies: tuple[Any, ...],
    geometries: tuple[Any | None, ...],
    dtype: jnp.dtype,
) -> RigidContactPlan:
    """Cache immutable geometry and quadrature buffers once per scene."""
    static_indices = frozenset(
        index for index, body in enumerate(bodies) if not body.rigid_body.dynamic
    )
    geometry_data = [
        None if index in static_indices else geometries[index].native_contact_data(dtype)
        for index in range(len(bodies))
    ]
    geometry_kind = jnp.asarray(
        [2 if index in static_indices else geometry_data[index].kind for index in range(len(bodies))],
        dtype=jnp.int32,
    )
    contact_point_parts: list[jax.Array] = []
    contact_weight_parts: list[jax.Array] = []
    contact_point_offsets = [0]
    pair_point_parts: list[jax.Array] = []
    pair_weight_parts: list[jax.Array] = []
    pair_point_offsets = [0]
    map_cell_parts: list[jax.Array] = []
    map_cell_offsets = [0]
    node_parts: list[jax.Array] = []
    node_offsets = [0]
    zero_real3 = jnp.zeros((3,), dtype=dtype)
    zero_int3 = jnp.zeros((3,), dtype=jnp.int32)
    map_domain_min: list[jax.Array] = []
    map_domain_max: list[jax.Array] = []
    map_resolution: list[jax.Array] = []
    map_cell_size: list[jax.Array] = []
    map_inv_cell_size: list[jax.Array] = []
    for index, body in enumerate(bodies):
        points = jnp.asarray(body.surface_local_points, dtype=dtype)
        weights = jnp.asarray(body.surface_weights, dtype=dtype)
        contact_point_parts.append(points)
        contact_weight_parts.append(weights)
        contact_point_offsets.append(contact_point_offsets[-1] + points.shape[0])
        pair_points = jnp.asarray(body.pair_local_points, dtype=dtype)
        pair_weights = jnp.asarray(body.pair_weights, dtype=dtype)
        pair_point_parts.append(pair_points)
        pair_weight_parts.append(pair_weights)
        pair_point_offsets.append(pair_point_offsets[-1] + pair_points.shape[0])
        data = geometry_data[index]
        if data is None:
            cells = jnp.empty((0, 32), dtype=jnp.int32)
            nodes = jnp.empty((0,), dtype=dtype)
            map_domain_min.append(zero_real3)
            map_domain_max.append(zero_real3)
            map_resolution.append(zero_int3)
            map_cell_size.append(zero_real3)
            map_inv_cell_size.append(zero_real3)
        else:
            cells = data.map_cells
            nodes = data.signed_distance_nodes
            map_domain_min.append(data.map_domain_min)
            map_domain_max.append(data.map_domain_max)
            map_resolution.append(data.map_resolution)
            map_cell_size.append(data.map_cell_size)
            map_inv_cell_size.append(data.map_inv_cell_size)
        map_cell_parts.append(cells)
        node_parts.append(nodes)
        map_cell_offsets.append(map_cell_offsets[-1] + cells.shape[0])
        node_offsets.append(node_offsets[-1] + nodes.shape[0])
    contact_points = jnp.concatenate(contact_point_parts, axis=0)
    contact_weights = jnp.concatenate(contact_weight_parts, axis=0)
    pair_contact_points = jnp.concatenate(pair_point_parts, axis=0)
    pair_contact_weights = jnp.concatenate(pair_weight_parts, axis=0)
    map_cells = jnp.concatenate(map_cell_parts, axis=0)
    signed_distance_nodes = jnp.concatenate(node_parts, axis=0)
    return RigidContactPlan(
        geometry_kind=geometry_kind,
        local_bounds_min=jnp.stack([jnp.asarray(body.box_min, dtype=dtype) for body in bodies]),
        local_bounds_max=jnp.stack([jnp.asarray(body.box_max, dtype=dtype) for body in bodies]),
        closed_faces=jnp.asarray([body.closed_faces for body in bodies], dtype=jnp.int32),
        contact_points=contact_points,
        contact_weights=contact_weights,
        contact_point_offsets=jnp.asarray(contact_point_offsets, dtype=jnp.int32),
        pair_contact_points=pair_contact_points,
        pair_contact_weights=pair_contact_weights,
        pair_contact_point_offsets=jnp.asarray(pair_point_offsets, dtype=jnp.int32),
        map_domain_min=jnp.stack(map_domain_min),
        map_domain_max=jnp.stack(map_domain_max),
        map_resolution=jnp.stack(map_resolution),
        map_cell_size=jnp.stack(map_cell_size),
        map_inv_cell_size=jnp.stack(map_inv_cell_size),
        map_cell_offsets=jnp.asarray(map_cell_offsets, dtype=jnp.int32),
        map_cells=map_cells,
        signed_distance_node_offsets=jnp.asarray(node_offsets, dtype=jnp.int32),
        signed_distance_nodes=signed_distance_nodes,
    )
