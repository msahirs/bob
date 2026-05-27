from __future__ import annotations

import numpy as np
import jax

from hagelslag.boundaries.rigid_body import RigidBodyState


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
