from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .volume_map import query_cubic_lagrange_field_and_gradient


def _world_points(local: jax.Array, position: jax.Array, rotation: jax.Array) -> jax.Array:
    return local @ rotation.T + position


def _append_volume_map_contacts(
    points: list[jax.Array],
    normals: list[jax.Array],
    gaps: list[jax.Array],
    weights: list[jax.Array],
    body_a: list[jax.Array],
    body_b: list[jax.Array],
    *,
    source_index: int,
    target_index: int,
    source: Any,
    target: Any,
    positions: jax.Array,
    rotations: jax.Array,
    dtype: jnp.dtype,
) -> None:
    local_source = jnp.asarray(source.surface_local_points, dtype=dtype)
    world = _world_points(local_source, positions[source_index], rotations[source_index])
    local_target = (world - positions[target_index]) @ rotations[target_index]
    grid = target
    distance, gradient_local = query_cubic_lagrange_field_and_gradient(
        local_target,
        grid.map_domain_min,
        grid.map_domain_max,
        grid.map_resolution,
        grid.map_cell_size,
        grid.map_inv_cell_size,
        grid.map_cells,
        grid.signed_distance_nodes,
    )
    gradient_world = gradient_local @ rotations[target_index].T
    gradient_norm = jnp.linalg.norm(gradient_world, axis=1)
    normal = gradient_world / jnp.maximum(gradient_norm[:, None], jnp.asarray(1.0e-12, dtype=dtype))
    inside_map = jnp.all(
        (local_target >= grid.map_domain_min[None, :]) & (local_target <= grid.map_domain_max[None, :]), axis=1
    )
    active_weight = jnp.where(
        inside_map & (gradient_norm > jnp.asarray(1.0e-9, dtype=dtype)),
        jnp.asarray(source.surface_weights, dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    count = local_source.shape[0]
    points.append(world)
    normals.append(normal)
    gaps.append(distance)
    weights.append(active_weight)
    body_a.append(jnp.full((count,), source_index, dtype=jnp.int32))
    body_b.append(jnp.full((count,), target_index, dtype=jnp.int32))


def build_rigid_contact_constraints(
    bodies: tuple[Any, ...],
    positions: jax.Array,
    rotations: jax.Array,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Builds all container and dynamic-body contact rows in one JAX graph."""
    points: list[jax.Array] = []
    normals: list[jax.Array] = []
    gaps: list[jax.Array] = []
    weights: list[jax.Array] = []
    body_a: list[jax.Array] = []
    body_b: list[jax.Array] = []
    static_indices = [i for i, body in enumerate(bodies) if not body.rigid_body.dynamic]
    dynamic_indices = [i for i, body in enumerate(bodies) if body.rigid_body.dynamic]

    # Domain containers are represented as six exact half spaces.
    for container_index in static_indices:
        container = bodies[container_index]
        for source_index in dynamic_indices:
            source = bodies[source_index]
            local_source = jnp.asarray(source.surface_local_points, dtype=dtype)
            world = _world_points(local_source, positions[source_index], rotations[source_index])
            container_local = (world - positions[container_index]) @ rotations[container_index]
            for face, closed in enumerate(container.closed_faces):
                if not closed:
                    continue
                axis = face // 2
                lower = face % 2 == 0
                gap = (
                    container_local[:, axis] - container.box_min[axis]
                    if lower
                    else container.box_max[axis] - container_local[:, axis]
                )
                normal_local = jnp.zeros((3,), dtype=dtype).at[axis].set(1.0 if lower else -1.0)
                normal_world = normal_local @ rotations[container_index].T
                count = local_source.shape[0]
                points.append(world)
                normals.append(jnp.broadcast_to(normal_world, world.shape))
                gaps.append(gap)
                weights.append(jnp.asarray(source.surface_weights, dtype=dtype))
                body_a.append(jnp.full((count,), source_index, dtype=jnp.int32))
                body_b.append(jnp.full((count,), -1, dtype=jnp.int32))

    # Two directed surface queries per unordered pair cover both geometries.
    for offset, a in enumerate(dynamic_indices):
        for b in dynamic_indices[offset + 1 :]:
            _append_volume_map_contacts(
                points, normals, gaps, weights, body_a, body_b,
                source_index=a, target_index=b, source=bodies[a], target=bodies[b],
                positions=positions, rotations=rotations, dtype=dtype,
            )
            _append_volume_map_contacts(
                points, normals, gaps, weights, body_a, body_b,
                source_index=b, target_index=a, source=bodies[b], target=bodies[a],
                positions=positions, rotations=rotations, dtype=dtype,
            )

    return tuple(jnp.concatenate(values, axis=0) for values in (points, normals, gaps, weights, body_a, body_b))
