from __future__ import annotations

from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

from hagelslag.boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData, volume_map_surface_samples
from hagelslag.boundaries.rigid_dynamics import (
    apply_bender_no_slip_constraints,
    apply_bender_rigid_body_forces,
    integrate_bender_rigid_bodies,
)
from hagelslag.boundaries.rigid_body import RigidBodyState
from hagelslag.boundaries.volume_map import BoxVolumeMap
from hagelslag.boundaries.jax_interface import BoundaryParticleData
from hagelslag.solvers.dfsph.neighbors import NeighborState
from hagelslag.solvers.dfsph.operators import compute_boundary_pressure_force_samples, compute_pressure_accel
from hagelslag.solvers.dfsph.params import DFSPHParameters
from hagelslag.viscosity.standard import compute_standard_viscosity_acceleration_and_boundary_forces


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


def _params(particle_count: int) -> DFSPHParameters:
    return DFSPHParameters(
        neighbor_search=None,
        bender=None,
        boundary_particles=BoundaryParticleData(
            positions=jnp.zeros((0, 3), dtype=jnp.float32),
            volumes=jnp.zeros(0, dtype=jnp.float32),
            table=None,
            has_particles=False,
        ),
        particle_count=particle_count,
        dtype=jnp.float32,
        density0=1000.0,
        fluid_volume=1.25e-4,
        support_radius=0.1,
        particle_diameter=0.05,
        particle_radius=0.025,
        viscosity=0.001,
        boundary_viscosity=0.01,
        gravity=(0.0, -9.81, 0.0),
        bender_constraint_tolerance=1.0e-6,
        bender_constraint_max_iterations=20,
        max_pressure_iterations=1,
        max_divergence_iterations=1,
        min_pressure_iterations=1,
        min_divergence_iterations=1,
        max_density_error_percent=0.1,
        max_divergence_error_percent=0.1,
        jacobi_omega=0.5,
        enable_pressure_warmstart=False,
        enable_divergence_warmstart=False,
        cfl_factor=0.5,
        cfl_min_time_step_size=0.001,
        cfl_max_time_step_size=0.001,
        use_bender_boundary=False,
        max_fluid_pairs=1,
        max_boundary_pairs=3,
    )


def _neighbor_state(
    *,
    boundary_owner: jax.Array,
    boundary_displacements: jax.Array,
    boundary_volume_gradients: jax.Array,
    boundary_volumes: jax.Array,
    boundary_pair_velocities: jax.Array,
) -> NeighborState:
    particle_count = 2
    boundary_valid = jnp.ones(boundary_owner.shape[0], dtype=bool)
    boundary_grad_sum = jnp.zeros((particle_count, 3), dtype=jnp.float32).at[boundary_owner].add(boundary_volume_gradients)
    boundary_velocity_grad = jnp.sum(boundary_pair_velocities * boundary_volume_gradients, axis=1)
    boundary_velocity_grad_sum = jnp.zeros(particle_count, dtype=jnp.float32).at[boundary_owner].add(boundary_velocity_grad)
    boundary_kernel_weighted_sum = jnp.zeros(particle_count, dtype=jnp.float32).at[boundary_owner].add(boundary_volumes)
    total_counts = jnp.zeros(particle_count, dtype=jnp.int32).at[boundary_owner].add(jnp.ones_like(boundary_owner))
    return NeighborState(
        fluid_pair_i=jnp.zeros(0, dtype=jnp.int32),
        fluid_pair_j=jnp.zeros(0, dtype=jnp.int32),
        fluid_displacements=jnp.zeros((0, 3), dtype=jnp.float32),
        fluid_volume_gradients=jnp.zeros((0, 3), dtype=jnp.float32),
        fluid_visc_scales=jnp.zeros(0, dtype=jnp.float32),
        fluid_kernel_sum=jnp.zeros(particle_count, dtype=jnp.float32),
        boundary_owner=boundary_owner,
        boundary_body_id=jnp.zeros(boundary_owner.shape[0], dtype=jnp.int32),
        boundary_valid=boundary_valid,
        boundary_displacements=boundary_displacements,
        boundary_dist2=jnp.sum(boundary_displacements * boundary_displacements, axis=1),
        boundary_volume_gradients=boundary_volume_gradients,
        boundary_volumes=boundary_volumes,
        boundary_pair_velocities=boundary_pair_velocities,
        fluid_volume_grad_sum=jnp.zeros((particle_count, 3), dtype=jnp.float32),
        fluid_volume_grad_sq_sum=jnp.zeros(particle_count, dtype=jnp.float32),
        boundary_grad_sum=boundary_grad_sum,
        boundary_kernel_weighted_sum=boundary_kernel_weighted_sum,
        boundary_velocity_grad_sum=boundary_velocity_grad_sum,
        total_neighbor_counts=total_counts,
        overflow_count=jnp.asarray(0, dtype=jnp.int32),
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


def test_boundary_pressure_force_samples_are_equal_and_opposite_to_fluid_acceleration():
    params = _params(2)
    pre = _neighbor_state(
        boundary_owner=jnp.asarray((0, 0, 1), dtype=jnp.int32),
        boundary_displacements=jnp.asarray(
            ((0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04)),
            dtype=jnp.float32,
        ),
        boundary_volume_gradients=jnp.asarray(
            ((0.2, -0.1, 0.0), (-0.3, 0.4, 0.1), (0.0, -0.2, 0.5)),
            dtype=jnp.float32,
        ),
        boundary_volumes=jnp.asarray((0.001, 0.0015, 0.002), dtype=jnp.float32),
        boundary_pair_velocities=jnp.zeros((3, 3), dtype=jnp.float32),
    )
    pressure_rho2 = jnp.asarray((3.0, 5.0), dtype=jnp.float32)

    fluid_accel = compute_pressure_accel(params, pre, pressure_rho2)
    _, rigid_forces, _ = compute_boundary_pressure_force_samples(
        params,
        pre,
        jnp.zeros((2, 3), dtype=jnp.float32),
        pressure_rho2,
    )

    mass = params.density0 * params.fluid_volume
    np.testing.assert_allclose(
        np.sum(np.asarray(rigid_forces), axis=0),
        -mass * np.sum(np.asarray(fluid_accel), axis=0),
        rtol=1.0e-6,
        atol=1.0e-7,
    )


def test_boundary_viscosity_force_samples_are_equal_and_opposite_to_fluid_acceleration():
    params = _params(2)
    pre = _neighbor_state(
        boundary_owner=jnp.asarray((0, 1), dtype=jnp.int32),
        boundary_displacements=jnp.asarray(((0.04, 0.0, 0.0), (0.0, 0.04, 0.0)), dtype=jnp.float32),
        boundary_volume_gradients=jnp.asarray(((0.2, -0.1, 0.0), (0.0, -0.2, 0.5)), dtype=jnp.float32),
        boundary_volumes=jnp.asarray((0.001, 0.002), dtype=jnp.float32),
        boundary_pair_velocities=jnp.asarray(((0.0, 0.0, 0.0), (0.0, 0.1, 0.0)), dtype=jnp.float32),
    )
    positions = jnp.asarray(((0.04, 0.0, 0.0), (0.0, 0.04, 0.0)), dtype=jnp.float32)
    velocities = jnp.asarray(((0.3, -0.1, 0.0), (0.1, 0.0, 0.2)), dtype=jnp.float32)
    densities = jnp.asarray((1000.0, 1000.0), dtype=jnp.float32)

    fluid_accel, _, rigid_forces, _ = compute_standard_viscosity_acceleration_and_boundary_forces(
        params,
        pre,
        positions,
        velocities,
        densities,
    )

    mass = params.density0 * params.fluid_volume
    np.testing.assert_allclose(
        np.sum(np.asarray(rigid_forces), axis=0),
        -mass * np.sum(np.asarray(fluid_accel), axis=0),
        rtol=1.0e-5,
        atol=1.0e-7,
    )


def test_bender_no_slip_constraint_matches_tangential_velocity_and_conserves_linear_momentum():
    params = replace(_params(2), use_bender_boundary=True, boundary_viscosity=0.0)
    body = RigidBodyState.dynamic_box(
        center=jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32),
        size=jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32),
        density=2.0,
    )
    volume_map = BoxVolumeMap(
        box_min=jnp.asarray((-0.5, -0.5, -0.5), dtype=jnp.float32),
        box_max=jnp.asarray((0.5, 0.5, 0.5), dtype=jnp.float32),
        support_radius=0.1,
        particle_radius=0.025,
        map_resolution=jnp.asarray((8, 8, 8), dtype=jnp.int32),
        solid_inside=True,
        cache_dir=None,
    )
    bender = Bender2019BoundarySet((_bender_runtime_from_map(volume_map, body),))
    pre = _neighbor_state(
        boundary_owner=jnp.asarray((0,), dtype=jnp.int32),
        boundary_displacements=jnp.asarray(((0.0, 0.06, 0.0),), dtype=jnp.float32),
        boundary_volume_gradients=jnp.asarray(((0.0, 1.0, 0.0),), dtype=jnp.float32),
        boundary_volumes=jnp.asarray((0.001,), dtype=jnp.float32),
        boundary_pair_velocities=jnp.zeros((1, 3), dtype=jnp.float32),
    )
    positions = jnp.asarray(((0.0, 0.56, 0.0), (0.3, 0.3, 0.3)), dtype=jnp.float32)
    velocities = jnp.asarray(((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)), dtype=jnp.float32)
    initial_momentum = params.density0 * params.fluid_volume * jnp.sum(velocities, axis=0)

    velocities, bender = apply_bender_no_slip_constraints(
        params,
        bender,
        pre,
        positions,
        velocities,
    )

    rb = bender.bodies[0].rigid_body
    sample_position = jnp.asarray(((0.0, 0.5, 0.0),), dtype=jnp.float32)
    relative_velocity = velocities[0] - rb.point_velocity(sample_position)[0]
    normal = jnp.asarray((0.0, 1.0, 0.0), dtype=jnp.float32)
    tangential_relative_velocity = relative_velocity - jnp.dot(relative_velocity, normal) * normal
    final_momentum = params.density0 * params.fluid_volume * jnp.sum(velocities, axis=0) + rb.mass * rb.velocity

    np.testing.assert_allclose(tangential_relative_velocity, np.zeros(3, dtype=np.float32), atol=1.0e-6)
    np.testing.assert_allclose(final_momentum, initial_momentum, rtol=1.0e-6, atol=1.0e-6)


def test_bender_no_slip_does_not_project_static_tank_boundary_particles():
    params = replace(_params(1), use_bender_boundary=True, boundary_viscosity=0.0)
    body = RigidBodyState.identity_box(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float32),
        jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float32),
    )
    volume_map = BoxVolumeMap(
        box_min=jnp.asarray((-0.5, -0.5, -0.5), dtype=jnp.float32),
        box_max=jnp.asarray((0.5, 0.5, 0.5), dtype=jnp.float32),
        support_radius=0.1,
        particle_radius=0.025,
        map_resolution=jnp.asarray((8, 8, 8), dtype=jnp.int32),
        solid_inside=False,
        cache_dir=None,
    )
    bender = _bender_runtime_from_map(volume_map, body)
    pre = _neighbor_state(
        boundary_owner=jnp.asarray((0,), dtype=jnp.int32),
        boundary_displacements=jnp.asarray(((0.04, 0.0, 0.0),), dtype=jnp.float32),
        boundary_volume_gradients=jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float32),
        boundary_volumes=jnp.asarray((0.001,), dtype=jnp.float32),
        boundary_pair_velocities=jnp.zeros((1, 3), dtype=jnp.float32),
    )
    positions = jnp.asarray(((0.04, 0.5, 0.5),), dtype=jnp.float32)
    velocities = jnp.asarray(((0.0, 1.0, 0.5),), dtype=jnp.float32)

    next_velocities, next_bender = apply_bender_no_slip_constraints(params, bender, pre, positions, velocities)

    np.testing.assert_allclose(next_velocities, velocities, rtol=0.0, atol=0.0)
    assert not next_bender.rigid_body.dynamic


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
    params = _params(1)

    for _ in range(5):
        bender = apply_bender_rigid_body_forces(
            bender,
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.zeros((1, 3), dtype=jnp.float32),
            jnp.asarray((-1,), dtype=jnp.int32),
            jnp.asarray((0.0, -9.81, 0.0), dtype=jnp.float32),
            jnp.asarray(0.004, dtype=jnp.float32),
        )
        bender = integrate_bender_rigid_bodies(params, bender, jnp.asarray(0.004, dtype=jnp.float32))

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
    params = _params(1)

    bender = apply_bender_rigid_body_forces(
        bender,
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.zeros((1, 3), dtype=jnp.float32),
        jnp.asarray((-1,), dtype=jnp.int32),
        jnp.zeros(3, dtype=jnp.float32),
        jnp.asarray(0.004, dtype=jnp.float32),
    )
    bender = integrate_bender_rigid_bodies(params, bender, jnp.asarray(0.004, dtype=jnp.float32))

    cube = bender.bodies[1].rigid_body
    assert float(cube.velocity[0]) <= 1.0e-5
    np.testing.assert_allclose(cube.angular_velocity, np.zeros(3, dtype=np.float32), atol=2.0e-4)
