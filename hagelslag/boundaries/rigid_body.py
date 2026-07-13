from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class RigidBodyState:
    position: jax.Array
    rotation: jax.Array
    velocity: jax.Array
    angular_velocity: jax.Array
    mass: jax.Array = field(default_factory=lambda: jnp.asarray(0.0))
    body_inertia_inverse: jax.Array = field(default_factory=lambda: jnp.zeros((3, 3), dtype=jnp.asarray(0.0).dtype))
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
        dtype = jnp.asarray(0.0).dtype
        domain_min = jnp.asarray(domain_min, dtype=dtype)
        domain_max = jnp.asarray(domain_max, dtype=domain_min.dtype)
        return cls(
            position=0.5 * (domain_min + domain_max),
            rotation=jnp.eye(3, dtype=domain_min.dtype),
            velocity=jnp.zeros(3, dtype=domain_min.dtype),
            angular_velocity=jnp.zeros(3, dtype=domain_min.dtype),
        )

    @classmethod
    def from_mass_properties(
        cls,
        center: jax.Array,
        mass: jax.Array,
        body_inertia_inverse: jax.Array,
        velocity: jax.Array | None = None,
        angular_velocity: jax.Array | None = None,
        rotation: jax.Array | None = None,
    ) -> "RigidBodyState":
        dtype = jnp.asarray(0.0).dtype
        center = jnp.asarray(center, dtype=dtype)
        return cls(
            position=center,
            rotation=jnp.eye(3, dtype=center.dtype) if rotation is None else jnp.asarray(rotation, dtype=center.dtype),
            velocity=jnp.zeros(3, dtype=center.dtype) if velocity is None else jnp.asarray(velocity, dtype=center.dtype),
            angular_velocity=(
                jnp.zeros(3, dtype=center.dtype)
                if angular_velocity is None
                else jnp.asarray(angular_velocity, dtype=center.dtype)
            ),
            mass=jnp.asarray(mass, dtype=center.dtype),
            body_inertia_inverse=jnp.asarray(body_inertia_inverse, dtype=center.dtype),
            dynamic=True,
        )

    @property
    def is_dynamic(self) -> bool:
        return self.dynamic

    def world_inertia_inverse(self) -> jax.Array:
        return self.rotation @ self.body_inertia_inverse @ self.rotation.T

    def local_to_world(self, points: jax.Array) -> jax.Array:
        """Maps body-local point(s) [.,3] to world space. Matches the C++
        boundary convention (WorldToLocal does x_local = R^T (x-pos), so the
        inverse is x_world = points @ R.T + pos with R = self.rotation)."""
        return points @ self.rotation.T + self.position

    def world_to_local(self, points: jax.Array) -> jax.Array:
        """Inverse of local_to_world: x_local = (points - position) @ rotation
        (== R^T (x - pos)), matching the C++ WorldToLocal convention."""
        return (points - self.position) @ self.rotation

    def rotate_local_to_world(self, vectors: jax.Array) -> jax.Array:
        """Rotates body-local vector(s) into world space (no translation)."""
        return vectors @ self.rotation.T

    def point_velocity(self, world_points: jax.Array) -> jax.Array:
        """Rigid point velocity v + omega x (x - com) at world point(s) [.,3]."""
        rel = world_points - self.position
        return self.velocity + jnp.cross(jnp.broadcast_to(self.angular_velocity, rel.shape), rel)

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

    def integrate(self, dt: jax.Array) -> "RigidBodyState":
        if not self.dynamic:
            return self
        position = self.position + dt * self.velocity
        rotation = _orthonormalize(_rotation_delta(self.angular_velocity, dt) @ self.rotation)
        return RigidBodyState(
            position=position,
            rotation=rotation,
            velocity=self.velocity,
            angular_velocity=self.angular_velocity,
            mass=self.mass,
            body_inertia_inverse=self.body_inertia_inverse,
            dynamic=True,
        )


def stack_kinematics(bodies: tuple["RigidBodyState", ...], dtype) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Stacks a tuple of RigidBodyState poses into [B, .] carry arrays
    (position, rotation, velocity, angular_velocity)."""
    if not bodies:
        raise ValueError("stack_kinematics requires at least one body")
    return (
        jnp.stack([jnp.asarray(b.position, dtype=dtype) for b in bodies]),
        jnp.stack([jnp.asarray(b.rotation, dtype=dtype) for b in bodies]),
        jnp.stack([jnp.asarray(b.velocity, dtype=dtype) for b in bodies]),
        jnp.stack([jnp.asarray(b.angular_velocity, dtype=dtype) for b in bodies]),
    )


def integrate_kinematics_batch(
    positions: jax.Array,
    rotations: jax.Array,
    velocities: jax.Array,
    angular_velocities: jax.Array,
    dynamic: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Integrates every rigid pose in one batched JAX operation."""
    candidate_positions = positions + dt * velocities
    deltas = jax.vmap(_rotation_delta, in_axes=(0, None))(angular_velocities, dt)
    candidate_rotations = jax.vmap(_orthonormalize)(jnp.einsum("bij,bjk->bik", deltas, rotations))
    mask = dynamic[:, None]
    matrix_mask = dynamic[:, None, None]
    return jnp.where(mask, candidate_positions, positions), jnp.where(matrix_mask, candidate_rotations, rotations)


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
