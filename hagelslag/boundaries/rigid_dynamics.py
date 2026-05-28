from __future__ import annotations

import jax
import jax.numpy as jnp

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
    if not isinstance(bender, Bender2019BoundarySet):
        rigid_body = bender.rigid_body.apply_forces_at(force_points, forces, dt)
        rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt).integrate(dt)
        return bender.with_rigid_body(rigid_body)

    updated_bodies = list(bender.bodies)
    for index, body in enumerate(bender.bodies):
        if not body.rigid_body.dynamic:
            continue

        body_forces = jnp.where((body_id == index)[:, None], forces, 0.0)
        rb = body.rigid_body

        rb = rb.apply_forces_at(force_points, body_forces, dt)
        rb = rb.add_force(rb.mass * gravity, dt)
        rb = _resolve_static_bender_surface_contacts(
            body.with_rigid_body(rb),
            bender,
            dt,
            max_iterations=contact_iterations,
        )
        rb = rb.integrate(dt)
        updated_bodies[index] = body.with_rigid_body(rb)

    return Bender2019BoundarySet(tuple(updated_bodies))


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
    normal_targets = jnp.where(distances > 0.0, -distances / dt, 0.0)
    active_base = contact_mask & (initial_normal_velocity < normal_targets)

    def build_face_contact(face_id: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        face_mask = active_base & (face_ids == face_id)
        face_weights = jnp.where(face_mask, surface_weights, 0.0)
        weight_sum = jnp.sum(face_weights)
        normalized_weights = jnp.where(weight_sum > 0.0, face_weights / weight_sum, 0.0)

        face_rel = jnp.sum(normalized_weights[:, None] * rel, axis=0)
        face_normal = jnp.sum(normalized_weights[:, None] * normals, axis=0)
        face_normal_norm = jnp.linalg.norm(face_normal)
        face_normal = face_normal / jnp.maximum(face_normal_norm, 1.0e-12)
        face_normal = face_normal * (weight_sum > 0.0).astype(face_normal.dtype)
        face_static_velocity = jnp.sum(normalized_weights[:, None] * static_velocities, axis=0)
        face_distance = jnp.min(jnp.where(face_mask, distances, jnp.inf))
        face_target_n = jnp.where(face_distance > 0.0, -face_distance / dt, 0.0)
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
