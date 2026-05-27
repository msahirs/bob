from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from hagelslag.boundaries.bender2019 import Bender2019RuntimeData, compute_bender_boundary_state, volume_map_surface_samples
from hagelslag.boundaries.rigid_body import RigidBodyState
from hagelslag.boundaries.volume_map import BoxVolumeMap, box_signed_distance


def _runtime_from_map(volume_map: BoxVolumeMap, body: RigidBodyState) -> Bender2019RuntimeData:
    grid = volume_map.m_map
    surface_local_points, surface_weights = volume_map_surface_samples(volume_map, jnp.float32)
    return Bender2019RuntimeData(
        rigid_body=body,
        box_min=jnp.asarray(volume_map.box_min, dtype=jnp.float32),
        box_max=jnp.asarray(volume_map.box_max, dtype=jnp.float32),
        map_domain_min=jnp.asarray(grid.m_domain_min, dtype=jnp.float32),
        map_domain_max=jnp.asarray(grid.m_domain_max, dtype=jnp.float32),
        map_resolution=jnp.asarray(grid.m_resolution, dtype=jnp.int32),
        map_cell_size=jnp.asarray(grid.m_cell_size, dtype=jnp.float32),
        map_inv_cell_size=jnp.asarray(grid.m_inv_cell_size, dtype=jnp.float32),
        map_cells=jnp.asarray(grid.m_cells, dtype=jnp.int32),
        signed_distance_nodes=jnp.asarray(grid.m_nodes[volume_map.m_signed_distance_field_id], dtype=jnp.float32),
        boundary_volume_nodes=jnp.asarray(grid.m_nodes[volume_map.m_boundary_volume_field_id], dtype=jnp.float32),
        surface_local_points=surface_local_points,
        surface_weights=surface_weights,
        support_radius=float(volume_map.support_radius),
        particle_radius=float(volume_map.particle_radius),
        map_thickness=float(volume_map.map_thickness),
        solid_inside=bool(volume_map.solid_inside),
    )


def test_solid_inside_box_uses_exterior_fluid_side():
    size = jnp.asarray((0.1, 0.1, 0.1), dtype=jnp.float32)
    body = RigidBodyState.dynamic_box(
        center=jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32),
        size=size,
        density=500.0,
    )
    volume_map = BoxVolumeMap(
        box_min=-0.5 * size,
        box_max=0.5 * size,
        support_radius=0.09,
        particle_radius=0.0225,
        map_resolution=jnp.asarray((12, 12, 12), dtype=jnp.int32),
        solid_inside=True,
        cache_dir=None,
    )
    data = _runtime_from_map(volume_map, body)
    fluid_outside = jnp.asarray(((0.08, 0.0, 0.0),), dtype=jnp.float32)

    active, volume, local_xj, _ = compute_bender_boundary_state(data, fluid_outside)
    xj_dist = box_signed_distance(local_xj, -0.5 * size, 0.5 * size, 0.0)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    assert float(xj_dist[0]) > 0.0


def test_container_box_keeps_interior_fluid_side():
    box_min = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32)
    box_max = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32)
    body = RigidBodyState.identity_box(box_min, box_max)
    volume_map = BoxVolumeMap(
        box_min=box_min - body.position,
        box_max=box_max - body.position,
        support_radius=0.09,
        particle_radius=0.0225,
        map_resolution=jnp.asarray((12, 12, 12), dtype=jnp.int32),
        solid_inside=False,
        cache_dir=None,
    )
    data = _runtime_from_map(volume_map, body)
    fluid_inside_near_wall = jnp.asarray(((0.03, 0.5, 0.5),), dtype=jnp.float32)

    active, volume, local_xj, _ = compute_bender_boundary_state(data, fluid_inside_near_wall)
    xj_world = body.local_to_world(local_xj)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    assert float(np.asarray(xj_world)[0, 0]) < 0.0


def test_container_box_is_closed_at_top():
    box_min = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32)
    box_max = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32)
    body = RigidBodyState.identity_box(box_min, box_max)
    volume_map = BoxVolumeMap(
        box_min=box_min - body.position,
        box_max=box_max - body.position,
        support_radius=0.09,
        particle_radius=0.0225,
        map_resolution=jnp.asarray((12, 12, 12), dtype=jnp.int32),
        solid_inside=False,
        cache_dir=None,
    )
    data = _runtime_from_map(volume_map, body)
    fluid_inside_near_top = jnp.asarray(((0.5, 0.97, 0.5),), dtype=jnp.float32)

    active, volume, local_xj, _ = compute_bender_boundary_state(data, fluid_inside_near_top)
    xj_world = body.local_to_world(local_xj)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    assert float(np.asarray(xj_world)[0, 1]) > 1.0
