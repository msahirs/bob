from __future__ import annotations

import jax
import jax.numpy as jnp

from .bender2019 import (
    Bender2019BoundarySet,
    Bender2019RuntimeData,
    query_bender_signed_distance_and_normal,
)


def advance_bender_rigid_bodies(
    bender,
    force_points: jax.Array,
    forces: jax.Array,
    body_id: jax.Array,
    gravity: jax.Array,
    dt: jax.Array,
):
    if isinstance(bender, Bender2019BoundarySet):
        updated = bender
        for index, body in enumerate(bender.bodies):
            body_forces = jnp.where((body_id == index)[:, None], forces, 0.0)
            rigid_body = body.rigid_body.apply_forces_at(force_points, body_forces, dt)
            rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt)
            if body.rigid_body.dynamic:
                rigid_body = _resolve_static_bender_surface_contacts(body.with_rigid_body(rigid_body), bender, dt)
            rigid_body = rigid_body.integrate(dt)
            updated = updated.with_body(index, body.with_rigid_body(rigid_body))
        return updated

    rigid_body = bender.rigid_body.apply_forces_at(force_points, forces, dt)
    rigid_body = rigid_body.add_force(rigid_body.mass * gravity, dt).integrate(dt)
    return bender.with_rigid_body(rigid_body)


def _resolve_static_bender_surface_contacts(
    dynamic_body: Bender2019RuntimeData,
    bender: Bender2019BoundarySet,
    dt: jax.Array,
):
    rigid_body = dynamic_body.rigid_body
    for static_body in bender.bodies:
        if static_body.rigid_body.dynamic:
            continue
        rigid_body = _resolve_surface_contact_against_static_body(dynamic_body.with_rigid_body(rigid_body), static_body, dt)
    return rigid_body


def _resolve_surface_contact_against_static_body(
    dynamic_body: Bender2019RuntimeData,
    static_body: Bender2019RuntimeData,
    dt: jax.Array,
    *,
    restitution: float = 0.0,
    friction: float = 0.0,
    contact_iterations: int = 4,
):
    dynamic_rigid = dynamic_body.rigid_body
    world_points = dynamic_rigid.local_to_world(dynamic_body.surface_local_points)
    local_static = static_body.rigid_body.world_to_local(world_points)
    dist, normal_local = query_bender_signed_distance_and_normal(static_body, local_static)
    normal_world = static_body.rigid_body.rotate_local_to_world(normal_local)
    dynamic_velocity = dynamic_rigid.point_velocity(world_points)
    static_velocity = static_body.rigid_body.point_velocity(world_points)
    relative_velocity = dynamic_velocity - static_velocity
    normal_velocity = jnp.sum(relative_velocity * normal_world, axis=1)
    predicted_dist = dist + dt * normal_velocity
    active = (dynamic_body.surface_weights > 0.0) & (predicted_dist < 0.0)
    return _apply_static_surface_contact_impulses(
        dynamic_rigid,
        static_body.rigid_body,
        world_points,
        normal_world,
        static_velocity,
        dynamic_body.surface_weights,
        active,
        jnp.asarray(restitution, dtype=world_points.dtype),
        jnp.asarray(friction, dtype=world_points.dtype),
        contact_iterations,
    )


def _apply_static_surface_contact_impulses(
    rigid_body,
    static_rigid_body,
    contact_points: jax.Array,
    normals: jax.Array,
    static_velocities: jax.Array,
    surface_weights: jax.Array,
    active_base: jax.Array,
    restitution: jax.Array,
    friction: jax.Array,
    contact_iterations: int,
):
    del static_rigid_body
    inv_mass = jnp.where(rigid_body.dynamic, 1.0 / jnp.maximum(rigid_body.mass, 1.0e-12), 0.0)
    inertia_inverse = rigid_body.world_inertia_inverse()
    rel = contact_points - rigid_body.position[None, :]
    contact_weight_sum = jnp.sum(jnp.where(active_base, surface_weights, 0.0))

    def solve_iteration(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], None]:
        velocity, angular_velocity = carry
        contact_velocity = velocity[None, :] + jnp.cross(jnp.broadcast_to(angular_velocity, rel.shape), rel)
        relative_velocity = contact_velocity - static_velocities
        normal_velocity = jnp.sum(relative_velocity * normals, axis=1)
        active = active_base & (normal_velocity < 0.0)
        weights = jnp.where(active, surface_weights, 0.0)

        rel_cross_normal = jnp.cross(rel, normals)
        normal_denominator = inv_mass + jnp.einsum(
            "ij,ij->i",
            rel_cross_normal,
            rel_cross_normal @ inertia_inverse,
        )
        normal_impulse_magnitude = -(1.0 + restitution) * normal_velocity / jnp.maximum(
            normal_denominator,
            1.0e-12,
        )
        normal_impulse_magnitude = jnp.where(active, jnp.maximum(normal_impulse_magnitude, 0.0), 0.0)
        sample_impulses = weights[:, None] * normal_impulse_magnitude[:, None] * normals

        tangent_velocity = relative_velocity - normal_velocity[:, None] * normals
        tangent_speed = jnp.linalg.norm(tangent_velocity, axis=1)
        tangent = tangent_velocity / jnp.maximum(tangent_speed[:, None], 1.0e-12)
        rel_cross_tangent = jnp.cross(rel, tangent)
        tangent_denominator = inv_mass + jnp.einsum(
            "ij,ij->i",
            rel_cross_tangent,
            rel_cross_tangent @ inertia_inverse,
        )
        tangent_impulse_magnitude = -tangent_speed / jnp.maximum(tangent_denominator, 1.0e-12)
        tangent_limit = friction * normal_impulse_magnitude
        tangent_impulse_magnitude = jnp.clip(tangent_impulse_magnitude, -tangent_limit, tangent_limit)
        tangent_impulses = weights[:, None] * tangent_impulse_magnitude[:, None] * tangent
        tangent_impulses = jnp.where((active & (tangent_speed > 1.0e-9))[:, None], tangent_impulses, 0.0)
        sample_impulses = sample_impulses + tangent_impulses

        total_impulse = jnp.sum(sample_impulses, axis=0)
        total_torque = jnp.sum(jnp.cross(rel, sample_impulses), axis=0)
        raw_delta_velocity = inv_mass * total_impulse
        raw_delta_angular_velocity = inertia_inverse @ total_torque
        response_velocity = raw_delta_velocity[None, :] + jnp.cross(
            jnp.broadcast_to(raw_delta_angular_velocity, rel.shape),
            rel,
        )
        normal_response = jnp.sum(response_velocity * normals, axis=1)
        target = jnp.sum(weights * jnp.maximum(-normal_velocity, 0.0))
        achieved = jnp.sum(weights * normal_response)
        scale = jnp.where(achieved > 1.0e-12, target / achieved, 0.0)
        scale = jnp.where(contact_weight_sum > 0.0, scale, 0.0)
        velocity = velocity + scale * raw_delta_velocity
        angular_velocity = angular_velocity + scale * raw_delta_angular_velocity
        return (velocity, angular_velocity), None

    velocity, angular_velocity = jax.lax.scan(
        solve_iteration,
        (rigid_body.velocity, rigid_body.angular_velocity),
        None,
        length=contact_iterations,
    )[0]
    velocity, angular_velocity = _limit_static_contact_energy_gain(rigid_body, velocity, angular_velocity)
    return rigid_body.with_kinematics(velocity=velocity, angular_velocity=angular_velocity)


def _limit_static_contact_energy_gain(
    rigid_body,
    velocity: jax.Array,
    angular_velocity: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    body_inertia = jnp.linalg.inv(rigid_body.body_inertia_inverse)
    local_to_world = rigid_body.rotation.T
    world_inertia = local_to_world @ body_inertia @ local_to_world.T

    def kinetic(v: jax.Array, w: jax.Array) -> jax.Array:
        return 0.5 * rigid_body.mass * jnp.dot(v, v) + 0.5 * jnp.dot(w, world_inertia @ w)

    velocity0 = rigid_body.velocity
    angular_velocity0 = rigid_body.angular_velocity
    delta_velocity = velocity - velocity0
    delta_angular_velocity = angular_velocity - angular_velocity0
    energy0 = kinetic(velocity0, angular_velocity0)
    energy1 = kinetic(velocity, angular_velocity)
    quadratic = kinetic(delta_velocity, delta_angular_velocity)
    linear = rigid_body.mass * jnp.dot(velocity0, delta_velocity) + jnp.dot(
        angular_velocity0,
        world_inertia @ delta_angular_velocity,
    )
    energy_preserving_scale = jnp.where(
        (quadratic > 1.0e-12) & (linear < 0.0),
        jnp.minimum(-linear / quadratic, 1.0),
        0.0,
    )
    scale = jnp.where(energy1 <= energy0 + 1.0e-9, 1.0, energy_preserving_scale)
    return velocity0 + scale * delta_velocity, angular_velocity0 + scale * delta_angular_velocity
