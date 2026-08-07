from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hagelslag.boundaries.boundary_model_bender2019 import Bender2019RuntimeData, volume_map_surface_samples
from hagelslag.boundaries.rigid_body import RigidBodyState
from hagelslag.boundaries.rigid_geometry import BoxGeometry
from hagelslag.boundaries.volume_map import BoxVolumeMap
from hagelslag.boundaries.boundary_step import (
    build_bender_boundary_map_plan,
    compute_volume_and_boundary_x,
)

_DIAGNOSTIC_SIZE = 32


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


def _query_boundary(body: Bender2019RuntimeData, fluid_positions: jax.Array):
    """Runs the real C++ boundary-update FFI (the same kernel the live solver
    uses) for a single body against explicit fluid positions and rigid pose."""
    n = fluid_positions.shape[0]
    active = jnp.ones((n,), dtype=jnp.bool_)
    velocities = jnp.zeros_like(fluid_positions)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), fluid_positions.dtype)
    plan = build_bender_boundary_map_plan((body,), fluid_positions.dtype)
    _pos_out, _vel_out, boundary_positions, boundary_volumes, _, _ = compute_volume_and_boundary_x(
        plan,
        fluid_positions,
        velocities,
        active,
        n,
        body_positions=body.rigid_body.position[None, :],
        body_rotations=body.rigid_body.rotation[None, :, :],
        body_velocities=body.rigid_body.velocity[None, :],
        body_angular_velocities=body.rigid_body.angular_velocity[None, :],
        dtype=fluid_positions.dtype,
        diag_aval=diag_aval,
    )
    is_active = boundary_volumes > 0.0
    return is_active, boundary_volumes, boundary_positions


def test_solid_inside_box_uses_exterior_fluid_side():
    size = jnp.asarray((0.1, 0.1, 0.1), dtype=jnp.float32)
    mass, inertia_inverse = BoxGeometry(tuple(float(v) for v in size)).mass_properties(500.0, jnp.float32)
    body = RigidBodyState.from_mass_properties(
        center=jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32),
        mass=mass,
        body_inertia_inverse=inertia_inverse,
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

    active, volume, xj = _query_boundary(data, fluid_outside)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    # xj = xi - d*normal lies behind the surface (inside the solid), so for a
    # solid_inside box with xi just outside the +x face, xj must sit further
    # in along +x, i.e. closer to the cube centre than xi.
    assert float(np.asarray(xj)[0, 0]) < float(fluid_outside[0, 0])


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

    active, volume, xj = _query_boundary(data, fluid_inside_near_wall)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    # Container wall at x=0: xj is pushed back behind the wall, i.e. to x < 0.
    assert float(np.asarray(xj)[0, 0]) < 0.0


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

    active, volume, xj = _query_boundary(data, fluid_inside_near_top)

    assert bool(active[0])
    assert float(volume[0]) > 0.0
    # Container closed at top wall y=1: xj is pushed back above it, i.e. y > 1.
    assert float(np.asarray(xj)[0, 1]) > 1.0
