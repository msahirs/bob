from __future__ import annotations

import jax
import jax.numpy as jnp

from ..solvers.dfsph.neighbors import NeighborState
from ..solvers.dfsph.params import DFSPHParameters
from .bender2019 import (
    Bender2019BoundarySet,
    Bender2019RuntimeData,
    query_bender_box_signed_distance_and_normal,
)


def advance_bender_rigid_bodies(
    bender,
    force_points: jax.Array,
    forces: jax.Array,
    body_id: jax.Array,
    gravity: jax.Array,
    dt: jax.Array,
    contact_iterations: int = 12,
):
    bender = apply_bender_rigid_body_forces(bender, force_points, forces, body_id, gravity, dt)
    return integrate_bender_rigid_bodies(bender, dt, contact_iterations=contact_iterations)


def apply_bender_rigid_body_forces(
    bender,
    force_points: jax.Array,
    forces: jax.Array,
    body_id: jax.Array,
    gravity: jax.Array,
    dt: jax.Array,
):
    if not isinstance(bender, Bender2019BoundarySet):
        rigid_body = bender.rigid_body.apply_forces_at(force_points, forces, dt)
        rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt)
        return bender.with_rigid_body(rigid_body)

    updated_bodies = list(bender.bodies)
    for index, body in enumerate(bender.bodies):
        if not body.rigid_body.dynamic:
            continue

        body_forces = jnp.where((body_id == index)[:, None], forces, 0.0)
        rb = body.rigid_body

        rb = rb.apply_forces_at(force_points, body_forces, dt)
        rb = rb.add_force(rb.mass * gravity, dt)
        updated_bodies[index] = body.with_rigid_body(rb)

    return Bender2019BoundarySet(tuple(updated_bodies))


def integrate_bender_rigid_bodies(
    bender,
    dt: jax.Array,
    contact_iterations: int = 12,
):
    if not isinstance(bender, Bender2019BoundarySet):
        return bender.with_rigid_body(bender.rigid_body.integrate(dt))

    updated_bodies = list(bender.bodies)
    for index, body in enumerate(bender.bodies):
        if not body.rigid_body.dynamic:
            continue

        rb = _resolve_static_bender_surface_contacts(
            body,
            bender,
            dt,
            max_iterations=contact_iterations,
        )
        updated_bodies[index] = body.with_rigid_body(rb.integrate(dt))

    return Bender2019BoundarySet(tuple(updated_bodies))


def apply_bender_no_slip_constraints(
    params: DFSPHParameters,
    bender,
    pre: NeighborState,
    positions: jax.Array,
    velocities: jax.Array,
):
    fluid_inv_mass = jnp.asarray(1.0 / (params.density0 * params.fluid_volume), dtype=params.dtype)

    if isinstance(bender, Bender2019BoundarySet):
        bodies = bender.bodies
    else:
        bodies = (bender,)

    def solve_body(body_index: int, body: Bender2019RuntimeData, velocities_now: jax.Array):
        rb = body.rigid_body
        if not rb.dynamic:
            return body, velocities_now
        owner = pre.boundary_owner
        local_positions = rb.world_to_local(positions[owner])
        distance, normal_local = query_bender_box_signed_distance_and_normal(body, local_positions)
        normal = rb.rotate_local_to_world(normal_local)
        sample_positions = positions[owner] - distance[:, None] * normal
        normal_length = jnp.linalg.norm(normal, axis=1, keepdims=True)
        normal = normal / jnp.maximum(normal_length, 1.0e-12)
        t1, t2 = _orthogonal_vectors(normal)
        valid = pre.boundary_valid & (pre.boundary_body_id == body_index) & (distance > 1.0e-6)
        inv_body_mass = jnp.where(rb.dynamic, 1.0 / jnp.maximum(rb.mass, 1.0e-12), 0.0)
        inertia_inverse = rb.world_inertia_inverse()

        def solve_pair(carry: tuple[jax.Array, jax.Array, jax.Array], pair_index: jax.Array):
            velocity, angular_velocity, velocities_current = carry
            particle = owner[pair_index]
            sample_position = sample_positions[pair_index]
            rel = sample_position - rb.position
            point_velocity = velocity + jnp.cross(angular_velocity, rel)
            relative_velocity = velocities_current[particle] - point_velocity
            rhs1 = -jnp.dot(relative_velocity, t1[pair_index])
            rhs2 = -jnp.dot(relative_velocity, t2[pair_index])

            k_t1 = _relative_velocity_delta_from_fluid_impulse(
                rel[None, :],
                t1[pair_index][None, :],
                fluid_inv_mass,
                inv_body_mass,
                inertia_inverse,
            )[0]
            k_t2 = _relative_velocity_delta_from_fluid_impulse(
                rel[None, :],
                t2[pair_index][None, :],
                fluid_inv_mass,
                inv_body_mass,
                inertia_inverse,
            )[0]
            k11 = jnp.dot(t1[pair_index], k_t1)
            k12 = jnp.dot(t1[pair_index], k_t2)
            k21 = jnp.dot(t2[pair_index], k_t1)
            k22 = jnp.dot(t2[pair_index], k_t2)
            determinant = k11 * k22 - k12 * k21
            active = valid[pair_index]
            determinant = jnp.where(active, determinant, 1.0)
            lambda1 = (rhs1 * k22 - k12 * rhs2) / determinant
            lambda2 = (k11 * rhs2 - rhs1 * k21) / determinant
            impulse = lambda1 * t1[pair_index] + lambda2 * t2[pair_index]
            impulse = jnp.where(active, impulse, jnp.zeros(3, dtype=velocities_current.dtype))
            rigid_impulse = -impulse
            velocities_current = velocities_current.at[particle].add(fluid_inv_mass * impulse)
            velocity = velocity + inv_body_mass * rigid_impulse
            angular_velocity = angular_velocity + inertia_inverse @ jnp.cross(rel, rigid_impulse)
            return (velocity, angular_velocity, velocities_current), None

        velocity, angular_velocity, velocities_now = jax.lax.scan(
            solve_pair,
            (rb.velocity, rb.angular_velocity, velocities_now),
            jnp.arange(owner.shape[0], dtype=jnp.int32),
        )[0]
        rb = rb.with_kinematics(velocity=velocity, angular_velocity=angular_velocity)
        return body.with_rigid_body(rb), velocities_now

    for _ in range(params.bender_no_slip_iterations):
        updated_bodies = []
        for body_index, body in enumerate(bodies):
            body, velocities = solve_body(body_index, body, velocities)
            updated_bodies.append(body)
        bodies = tuple(updated_bodies)

    if isinstance(bender, Bender2019BoundarySet):
        return velocities, Bender2019BoundarySet(bodies)
    return velocities, bodies[0]


def _orthogonal_vectors(normals: jax.Array) -> tuple[jax.Array, jax.Array]:
    ref_x = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=normals.dtype), normals.shape)
    ref_y = jnp.broadcast_to(jnp.asarray((0.0, 1.0, 0.0), dtype=normals.dtype), normals.shape)
    ref = jnp.where((jnp.abs(normals[:, 0]) < 0.9)[:, None], ref_x, ref_y)
    t1 = jnp.cross(normals, ref)
    t1 = t1 / jnp.maximum(jnp.linalg.norm(t1, axis=1, keepdims=True), 1.0e-12)
    return t1, jnp.cross(normals, t1)


def _relative_velocity_delta_from_fluid_impulse(
    rel: jax.Array,
    impulse_direction: jax.Array,
    fluid_inv_mass: jax.Array,
    rigid_inv_mass: jax.Array,
    rigid_inertia_inverse: jax.Array,
) -> jax.Array:
    rigid_impulse = -impulse_direction
    angular_delta = jnp.cross(rel, rigid_impulse) @ rigid_inertia_inverse.T
    rigid_point_delta = rigid_inv_mass * rigid_impulse + jnp.cross(angular_delta, rel)
    return fluid_inv_mass * impulse_direction - rigid_point_delta


def _resolve_static_bender_surface_contacts(
    dynamic_body: Bender2019RuntimeData,
    bender: Bender2019BoundarySet,
    dt: jax.Array,
    max_iterations: int,
):
    rigid_body = dynamic_body.rigid_body
    world_points = rigid_body.local_to_world(dynamic_body.surface_local_points)

    for static_body in bender.bodies:
        if static_body.rigid_body.dynamic:
            continue

        local_points = static_body.rigid_body.world_to_local(world_points)
        distances, normals_local = query_bender_box_signed_distance_and_normal(
            static_body,
            local_points,
        )
        normals_world = static_body.rigid_body.rotate_local_to_world(normals_local)
        face_axis = jnp.argmax(jnp.abs(normals_local), axis=1)
        face_sign = (jnp.take_along_axis(normals_local, face_axis[:, None], axis=1)[:, 0] > 0.0).astype(jnp.int32)
        face_ids = 2 * face_axis + face_sign

        rigid_body = _apply_static_surface_contact_impulses(
            rigid_body,
            static_body.rigid_body,
            world_points,
            normals_world,
            static_body.rigid_body.point_velocity(world_points),
            dynamic_body.surface_weights,
            face_ids,
            dynamic_body.surface_weights > 0.0,
            restitution=jnp.asarray(0.0),
            friction=jnp.asarray(0.0),
            max_iterations=max_iterations,
            dt=dt,
            distances=distances,
        )

    return rigid_body


def _apply_static_surface_contact_impulses(
    rigid_body,
    static_rigid_body,
    contact_points: jax.Array,
    normals: jax.Array,
    static_velocities: jax.Array,
    surface_weights: jax.Array,
    face_ids: jax.Array,
    contact_mask: jax.Array,
    restitution: jax.Array,
    friction: jax.Array,
    max_iterations: int,
    dt: jax.Array,
    distances: jax.Array,
):
    del static_rigid_body, friction
    inv_mass = jnp.where(rigid_body.dynamic, 1.0 / jnp.maximum(rigid_body.mass, 1.0e-12), 0.0)
    inertia_inverse = rigid_body.world_inertia_inverse()
    rel = contact_points - rigid_body.position[None, :]
    initial_contact_velocity = rigid_body.velocity[None, :] + jnp.cross(
        jnp.broadcast_to(rigid_body.angular_velocity, rel.shape),
        rel,
    )
    initial_relative_velocity = initial_contact_velocity - static_velocities
    initial_normal_velocity = jnp.sum(initial_relative_velocity * normals, axis=1)
    del dt
    active_base = contact_mask & (distances <= 0.0) & (initial_normal_velocity < 0.0)

    def build_face_contact(face_id: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        face_mask = active_base & (face_ids == face_id)
        face_weights = jnp.where(face_mask, 1.0, 0.0)
        weight_sum = jnp.sum(face_weights)
        normalized_weights = jnp.where(weight_sum > 0.0, face_weights / weight_sum, 0.0)

        face_rel = jnp.sum(normalized_weights[:, None] * rel, axis=0)
        face_normal = jnp.sum(normalized_weights[:, None] * normals, axis=0)
        face_normal_norm = jnp.linalg.norm(face_normal)
        face_normal = face_normal / jnp.maximum(face_normal_norm, 1.0e-12)
        face_normal = face_normal * (weight_sum > 0.0).astype(face_normal.dtype)
        face_static_velocity = jnp.sum(normalized_weights[:, None] * static_velocities, axis=0)
        face_target_n = jnp.asarray(0.0, dtype=rigid_body.position.dtype)
        rel_cross_normal = jnp.cross(face_rel, face_normal)
        denominator = inv_mass + jnp.dot(rel_cross_normal, rel_cross_normal @ inertia_inverse)
        denominator = jnp.where(weight_sum > 0.0, denominator, 1.0)
        return face_rel, face_normal, face_static_velocity, face_target_n, denominator

    face_rel, face_normal, face_static_velocity, face_target_n, denominator = jax.vmap(build_face_contact)(
        jnp.arange(6, dtype=jnp.int32)
    )

    def solve_constraint(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        index: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        velocity, angular_velocity, lambdas = carry
        contact_velocity = velocity + jnp.cross(angular_velocity, face_rel[index])
        relative_velocity = contact_velocity - face_static_velocity[index]
        v_n = jnp.dot(relative_velocity, face_normal[index])
        delta_lambda = (face_target_n[index] - v_n - restitution * jnp.minimum(v_n, 0.0)) / jnp.maximum(
            denominator[index],
            1.0e-12,
        )
        new_lambda = jnp.maximum(lambdas[index] + delta_lambda, 0.0)
        delta_lambda = new_lambda - lambdas[index]
        impulse = delta_lambda * face_normal[index]
        velocity = velocity + inv_mass * impulse
        angular_velocity = angular_velocity + inertia_inverse @ jnp.cross(face_rel[index], impulse)
        lambdas = lambdas.at[index].set(new_lambda)
        return (velocity, angular_velocity, lambdas), None

    def solve_iteration(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        return jax.lax.scan(solve_constraint, carry, jnp.arange(6, dtype=jnp.int32))[0], None

    velocity, angular_velocity, _ = jax.lax.scan(
        solve_iteration,
        (rigid_body.velocity, rigid_body.angular_velocity, jnp.zeros(6, dtype=rigid_body.position.dtype)),
        None,
        length=max_iterations,
    )[0]

    return rigid_body.with_kinematics(velocity=velocity, angular_velocity=angular_velocity)
