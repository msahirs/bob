from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class RigidBodyState:
    position: jax.Array
    rotation: jax.Array
    velocity: jax.Array
    angular_velocity: jax.Array
    mass: jax.Array = field(default_factory=lambda: jnp.asarray(0.0, dtype=jnp.float32))
    body_inertia_inverse: jax.Array = field(default_factory=lambda: jnp.zeros((3, 3), dtype=jnp.float32))
    dynamic: bool = False

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], bool]:
        return (
            (
                self.position,
                self.rotation,
                self.velocity,
                self.angular_velocity,
                self.mass,
                self.body_inertia_inverse,
            ),
            self.dynamic,
        )

    @classmethod
    def tree_unflatten(cls, aux_data: bool, children: tuple[jax.Array, ...]) -> "RigidBodyState":
        return cls(
            position=children[0],
            rotation=children[1],
            velocity=children[2],
            angular_velocity=children[3],
            mass=children[4],
            body_inertia_inverse=children[5],
            dynamic=aux_data,
        )

    @classmethod
    def identity_box(cls, domain_min: jax.Array, domain_max: jax.Array) -> "RigidBodyState":
        domain_min = jnp.asarray(domain_min, dtype=jnp.float32)
        domain_max = jnp.asarray(domain_max, dtype=jnp.float32)
        return cls(
            position=0.5 * (domain_min + domain_max),
            rotation=jnp.eye(3, dtype=jnp.float32),
            velocity=jnp.zeros(3, dtype=jnp.float32),
            angular_velocity=jnp.zeros(3, dtype=jnp.float32),
        )

    @classmethod
    def dynamic_box(
        cls,
        center: jax.Array,
        size: jax.Array,
        density: float,
        velocity: jax.Array | None = None,
        angular_velocity: jax.Array | None = None,
        rotation: jax.Array | None = None,
    ) -> "RigidBodyState":
        center = jnp.asarray(center, dtype=jnp.float32)
        size = jnp.asarray(size, dtype=jnp.float32)
        mass = jnp.asarray(float(density), dtype=jnp.float32) * jnp.prod(size)
        sx, sy, sz = size
        inertia = (mass / 12.0) * jnp.asarray(
            (
                sy * sy + sz * sz,
                sx * sx + sz * sz,
                sx * sx + sy * sy,
            ),
            dtype=jnp.float32,
        )
        return cls(
            position=center,
            rotation=jnp.eye(3, dtype=jnp.float32) if rotation is None else jnp.asarray(rotation, dtype=jnp.float32),
            velocity=jnp.zeros(3, dtype=jnp.float32) if velocity is None else jnp.asarray(velocity, dtype=jnp.float32),
            angular_velocity=(
                jnp.zeros(3, dtype=jnp.float32)
                if angular_velocity is None
                else jnp.asarray(angular_velocity, dtype=jnp.float32)
            ),
            mass=mass,
            body_inertia_inverse=jnp.diag(1.0 / jnp.maximum(inertia, 1.0e-12)),
            dynamic=True,
        )

    @property
    def is_dynamic(self) -> bool:
        return self.dynamic

    @partial(jax.jit, static_argnames=("out",))
    def world_to_local(self, points: jax.Array, out: jax.Array | None = None) -> jax.Array:
        del out
        return (jnp.asarray(points, dtype=self.position.dtype) - self.position[None, :]) @ self.rotation

    @partial(jax.jit, static_argnames=("out",))
    def local_to_world(self, points: jax.Array, out: jax.Array | None = None) -> jax.Array:
        del out
        return jnp.asarray(points, dtype=self.position.dtype) @ self.rotation.T + self.position[None, :]

    @partial(jax.jit, static_argnames=("out",))
    def rotate_local_to_world(self, vectors: jax.Array, out: jax.Array | None = None) -> jax.Array:
        del out
        return jnp.asarray(vectors, dtype=self.position.dtype) @ self.rotation.T

    @partial(jax.jit, static_argnames=("out",))
    def point_velocity(self, points: jax.Array, out: jax.Array | None = None) -> jax.Array:
        del out
        points = jnp.asarray(points, dtype=self.position.dtype)
        rel = points - self.position[None, :]
        return self.velocity[None, :] + jnp.cross(jnp.broadcast_to(self.angular_velocity, rel.shape), rel)

    @jax.jit
    def world_inertia_inverse(self) -> jax.Array:
        local_to_world = self.rotation.T
        return local_to_world @ self.body_inertia_inverse @ local_to_world.T

    @jax.jit
    def add_force(self, force: jax.Array, dt: jax.Array) -> "RigidBodyState":
        if not self.dynamic:
            return self
        force = jnp.asarray(force, dtype=self.position.dtype)
        velocity = self.velocity + (dt / self.mass) * force
        return RigidBodyState(
            position=self.position,
            rotation=self.rotation,
            velocity=velocity,
            angular_velocity=self.angular_velocity,
            mass=self.mass,
            body_inertia_inverse=self.body_inertia_inverse,
            dynamic=True,
        )

    @jax.jit
    def add_torque(self, torque: jax.Array, dt: jax.Array) -> "RigidBodyState":
        if not self.dynamic:
            return self
        torque = jnp.asarray(torque, dtype=self.position.dtype)
        angular_velocity = self.angular_velocity + dt * (self.world_inertia_inverse() @ torque)
        return RigidBodyState(
            position=self.position,
            rotation=self.rotation,
            velocity=self.velocity,
            angular_velocity=angular_velocity,
            mass=self.mass,
            body_inertia_inverse=self.body_inertia_inverse,
            dynamic=True,
        )

    @jax.jit
    def add_force_at(self, point: jax.Array, force: jax.Array, dt: jax.Array) -> "RigidBodyState":
        point = jnp.asarray(point, dtype=self.position.dtype)
        force = jnp.asarray(force, dtype=self.position.dtype)
        torque = jnp.cross(point - self.position, force)
        return self.add_force(force, dt).add_torque(torque, dt)

    @jax.jit
    def force_and_torque_from_forces_at(self, points: jax.Array, forces: jax.Array) -> tuple[jax.Array, jax.Array]:
        points = jnp.asarray(points, dtype=self.position.dtype)
        forces = jnp.asarray(forces, dtype=self.position.dtype)
        force = jnp.sum(forces, axis=0)
        torque = jnp.sum(jnp.cross(points - self.position[None, :], forces), axis=0)
        return force, torque

    @jax.jit
    def apply_forces_at(self, points: jax.Array, forces: jax.Array, dt: jax.Array) -> "RigidBodyState":
        force, torque = self.force_and_torque_from_forces_at(points, forces)
        return self.add_force(force, dt).add_torque(torque, dt)

    def with_kinematics(
        self,
        *,
        position: jax.Array | None = None,
        rotation: jax.Array | None = None,
        velocity: jax.Array | None = None,
        angular_velocity: jax.Array | None = None,
    ) -> "RigidBodyState":
        return RigidBodyState(
            position=self.position if position is None else position,
            rotation=self.rotation if rotation is None else rotation,
            velocity=self.velocity if velocity is None else velocity,
            angular_velocity=self.angular_velocity if angular_velocity is None else angular_velocity,
            mass=self.mass,
            body_inertia_inverse=self.body_inertia_inverse,
            dynamic=self.dynamic,
        )

    @jax.jit
    def integrate(self, dt: jax.Array) -> "RigidBodyState":
        if not self.dynamic:
            return self
        position = self.position + dt * self.velocity
        local_to_world = _rotation_delta(self.angular_velocity, dt) @ self.rotation.T
        rotation = _orthonormalize(local_to_world).T
        return RigidBodyState(
            position=position,
            rotation=rotation,
            velocity=self.velocity,
            angular_velocity=self.angular_velocity,
            mass=self.mass,
            body_inertia_inverse=self.body_inertia_inverse,
            dynamic=True,
        )


def _skew(vector: jax.Array) -> jax.Array:
    x, y, z = vector
    zero = jnp.asarray(0.0, dtype=vector.dtype)
    return jnp.stack(
        (
            jnp.stack((zero, -z, y)),
            jnp.stack((z, zero, -x)),
            jnp.stack((-y, x, zero)),
        ),
        axis=0,
    )


def _rotation_delta(angular_velocity: jax.Array, dt: jax.Array) -> jax.Array:
    omega_norm = jnp.linalg.norm(angular_velocity)
    angle = omega_norm * dt
    axis = angular_velocity / jnp.maximum(omega_norm, 1.0e-12)
    cross = _skew(axis)
    eye = jnp.eye(3, dtype=angular_velocity.dtype)
    return eye + jnp.sin(angle) * cross + (1.0 - jnp.cos(angle)) * (cross @ cross)


def _orthonormalize(local_to_world: jax.Array) -> jax.Array:
    u, _, vh = jnp.linalg.svd(local_to_world, full_matrices=False)
    rotation = u @ vh
    det = jnp.linalg.det(rotation)
    u = u.at[:, -1].set(jnp.where(det < 0.0, -u[:, -1], u[:, -1]))
    return u @ vh
