from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from hagelslag.boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData, volume_map_surface_samples
from hagelslag.boundaries.rigid_dynamics import advance_bender_rigid_bodies
from hagelslag.boundaries.rigid_body import RigidBodyState
from hagelslag.boundaries.volume_map import BoxVolumeMap


def _bender_runtime_from_map(volume_map: BoxVolumeMap, body: RigidBodyState) -> Bender2019RuntimeData:
    grid = volume_map.m_map
    surface_local_points, surface_weights = volume_map_surface_samples(volume_map, jnp.float32)
    signed_distance = jnp.asarray(grid.m_nodes[volume_map.m_signed_distance_field_id], dtype=jnp.float32)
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
        signed_distance_nodes=signed_distance,
        boundary_volume_nodes=jnp.asarray(grid.m_nodes[volume_map.m_boundary_volume_field_id], dtype=jnp.float32),
        surface_local_points=surface_local_points,
        surface_weights=surface_weights,
        support_radius=float(volume_map.support_radius),
        particle_radius=float(volume_map.particle_radius),
        map_thickness=float(volume_map.map_thickness),
        solid_inside=bool(volume_map.solid_inside),
        closed_faces=tuple(bool(v) for v in volume_map.closed_faces),
    )


def test_static_body_ignores_force_and_torque():
    body = RigidBodyState.identity_box(
        np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        np.asarray((1.0, 1.0, 1.0), dtype=np.float32),
    )

    moved = body.add_force(np.asarray((10.0, 0.0, 0.0), dtype=np.float32), 0.1)
    moved = moved.add_torque(np.asarray((0.0, 0.0, 10.0), dtype=np.float32), 0.1)
    moved = moved.integrate(0.1)

    np.testing.assert_allclose(moved.position, body.position)
    np.testing.assert_allclose(moved.velocity, body.velocity)
    np.testing.assert_allclose(moved.angular_velocity, body.angular_velocity)
    assert not moved.is_dynamic


def test_dynamic_box_force_matches_splishsplash_velocity_update():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        size=np.asarray((0.1, 0.1, 0.1), dtype=np.float32),
        density=500.0,
    )

    updated = body.add_force(np.asarray((1.0, 2.0, 3.0), dtype=np.float32), 0.2)

    mass = 500.0 * 0.1 * 0.1 * 0.1
    np.testing.assert_allclose(updated.velocity, np.asarray((1.0, 2.0, 3.0)) * 0.2 / mass, rtol=1e-6)


def test_dynamic_box_torque_uses_world_inverse_inertia():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        size=np.asarray((0.1, 0.2, 0.3), dtype=np.float32),
        density=500.0,
    )

    updated = body.add_torque(np.asarray((0.0, 1.0, 0.0), dtype=np.float32), 0.25)

    mass = 500.0 * 0.1 * 0.2 * 0.3
    inertia_y = mass * (0.1 * 0.1 + 0.3 * 0.3) / 12.0
    np.testing.assert_allclose(updated.angular_velocity, np.asarray((0.0, 0.25 / inertia_y, 0.0)), rtol=1e-6)


def test_point_velocity_includes_angular_velocity():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((1.0, 2.0, 3.0), dtype=np.float32),
        size=np.asarray((0.1, 0.1, 0.1), dtype=np.float32),
        density=500.0,
        velocity=np.asarray((0.5, 0.0, 0.0), dtype=np.float32),
        angular_velocity=np.asarray((0.0, 0.0, 2.0), dtype=np.float32),
    )

    points = np.asarray([[1.0, 3.0, 3.0]], dtype=np.float32)
    velocity = body.point_velocity(points)

    np.testing.assert_allclose(velocity, np.asarray([[-1.5, 0.0, 0.0]], dtype=np.float32), rtol=1e-6)


def test_dynamic_updates_are_jittable():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        size=np.asarray((0.1, 0.1, 0.1), dtype=np.float32),
        density=500.0,
    )

    @jax.jit
    def update(item: RigidBodyState) -> RigidBodyState:
        item = item.add_force(np.asarray((1.0, 0.0, 0.0), dtype=np.float32), 0.1)
        return item.integrate(0.1)

    updated = update(body)

    mass = 500.0 * 0.1 * 0.1 * 0.1
    np.testing.assert_allclose(updated.velocity, np.asarray((0.1 / mass, 0.0, 0.0)), rtol=1e-6)
    np.testing.assert_allclose(updated.position, np.asarray((0.01 / mass, 0.0, 0.0)), rtol=1e-6)


def test_apply_forces_at_reduces_like_splishsplash_boundary_model():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        size=np.asarray((1.0, 1.0, 1.0), dtype=np.float32),
        density=2.0,
    )
    points = np.asarray(
        (
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
        ),
        dtype=np.float32,
    )
    forces = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
        dtype=np.float32,
    )

    updated = body.apply_forces_at(points, forces, 0.1)

    np.testing.assert_allclose(updated.velocity, np.asarray((0.1, 0.0, 0.0), dtype=np.float32), rtol=1.0e-6)
    np.testing.assert_allclose(updated.angular_velocity, np.zeros(3, dtype=np.float32), atol=1.0e-6)


def test_apply_forces_at_accumulates_torque_about_body_center():
    body = RigidBodyState.dynamic_box(
        center=np.asarray((0.0, 0.0, 0.0), dtype=np.float32),
        size=np.asarray((1.0, 1.0, 1.0), dtype=np.float32),
        density=2.0,
    )
    points = np.asarray(((0.0, 1.0, 0.0),), dtype=np.float32)
    forces = np.asarray(((1.0, 0.0, 0.0),), dtype=np.float32)

    force, torque = body.force_and_torque_from_forces_at(points, forces)

    np.testing.assert_allclose(force, np.asarray((1.0, 0.0, 0.0), dtype=np.float32), rtol=1.0e-6)
    np.testing.assert_allclose(torque, np.asarray((0.0, 0.0, -1.0), dtype=np.float32), rtol=1.0e-6)


def test_bender_surface_contact_holds_dynamic_cube_on_static_floor():
    domain_min = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32)
    domain_max = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32)
    support_radius = 0.09
    particle_radius = 0.0225
    map_resolution = jnp.asarray((12, 12, 12), dtype=jnp.int32)
    tank_body = RigidBodyState.identity_box(domain_min, domain_max)
    tank_map = BoxVolumeMap(
        box_min=domain_min - tank_body.position,
        box_max=domain_max - tank_body.position,
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=map_resolution,
        solid_inside=False,
        cache_dir=None,
    )
    cube_size = jnp.asarray((0.1, 0.1, 0.1), dtype=jnp.float32)
    cube_body = RigidBodyState.dynamic_box(
        center=jnp.asarray((0.5, 0.05, 0.5), dtype=jnp.float32),
        size=cube_size,
        density=500.0,
    )
    cube_map = BoxVolumeMap(
        box_min=-0.5 * cube_size,
        box_max=0.5 * cube_size,
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=map_resolution,
        solid_inside=True,
        cache_dir=None,
    )
    bender = Bender2019BoundarySet(
        (
            _bender_runtime_from_map(tank_map, tank_body),
            _bender_runtime_from_map(cube_map, cube_body),
        )
    )

    for _ in range(5):
        bender = advance_bender_rigid_bodies(
            bender,
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.asarray((-1,), dtype=jnp.int32),
            jnp.asarray((0.0, -9.81, 0.0), dtype=jnp.float32),
            jnp.asarray(0.004, dtype=jnp.float32),
        )

    cube = bender.bodies[1].rigid_body
    np.testing.assert_allclose(cube.position, np.asarray((0.5, 0.05, 0.5), dtype=np.float32), atol=2.0e-5)
    np.testing.assert_allclose(cube.velocity, np.zeros(3, dtype=np.float32), atol=2.0e-5)
    np.testing.assert_allclose(cube.angular_velocity, np.zeros(3, dtype=np.float32), atol=2.0e-5)


def test_bender_surface_contact_centered_wall_impact_does_not_spin_cube():
    domain_min = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32)
    domain_max = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32)
    support_radius = 0.09
    particle_radius = 0.0225
    map_resolution = jnp.asarray((12, 12, 12), dtype=jnp.int32)
    tank_body = RigidBodyState.identity_box(domain_min, domain_max)
    tank_map = BoxVolumeMap(
        box_min=domain_min - tank_body.position,
        box_max=domain_max - tank_body.position,
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=map_resolution,
        solid_inside=False,
        cache_dir=None,
    )
    cube_size = jnp.asarray((0.1, 0.1, 0.1), dtype=jnp.float32)
    cube_body = RigidBodyState.dynamic_box(
        center=jnp.asarray((0.95, 0.5, 0.5), dtype=jnp.float32),
        size=cube_size,
        density=500.0,
        velocity=jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float32),
    )
    cube_map = BoxVolumeMap(
        box_min=-0.5 * cube_size,
        box_max=0.5 * cube_size,
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=map_resolution,
        solid_inside=True,
        cache_dir=None,
    )
    bender = Bender2019BoundarySet(
        (
            _bender_runtime_from_map(tank_map, tank_body),
            _bender_runtime_from_map(cube_map, cube_body),
        )
    )

    bender = advance_bender_rigid_bodies(
        bender,
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.asarray((-1,), dtype=jnp.int32),
        jnp.zeros(3, dtype=jnp.float32),
        jnp.asarray(0.004, dtype=jnp.float32),
    )

    cube = bender.bodies[1].rigid_body
    assert float(cube.velocity[0]) <= 1.0e-5
    np.testing.assert_allclose(cube.angular_velocity, np.zeros(3, dtype=np.float32), atol=2.0e-4)
