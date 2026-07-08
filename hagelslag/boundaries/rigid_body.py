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
    def dynamic_box(
        cls,
        center: jax.Array,
        size: jax.Array,
        density: float,
        velocity: jax.Array | None = None,
        angular_velocity: jax.Array | None = None,
        rotation: jax.Array | None = None,
    ) -> "RigidBodyState":
        dtype = jnp.asarray(0.0).dtype
        center = jnp.asarray(center, dtype=dtype)
        size = jnp.asarray(size, dtype=center.dtype)
        mass = jnp.asarray(float(density), dtype=center.dtype) * jnp.prod(size)
        sx, sy, sz = size
        inertia = (mass / 12.0) * jnp.asarray(
            (
                sy * sy + sz * sz,
                sx * sx + sz * sz,
                sx * sx + sy * sy,
            ),
            dtype=center.dtype,
        )
        return cls(
            position=center,
            rotation=jnp.eye(3, dtype=center.dtype) if rotation is None else jnp.asarray(rotation, dtype=center.dtype),
            velocity=jnp.zeros(3, dtype=center.dtype) if velocity is None else jnp.asarray(velocity, dtype=center.dtype),
            angular_velocity=(
                jnp.zeros(3, dtype=center.dtype)
                if angular_velocity is None
                else jnp.asarray(angular_velocity, dtype=center.dtype)
            ),
            mass=mass,
            body_inertia_inverse=jnp.diag(1.0 / jnp.maximum(inertia, 1.0e-12)),
            dynamic=True,
        )

    @property
    def is_dynamic(self) -> bool:
        return self.dynamic

    def world_inertia_inverse(self) -> jax.Array:
        local_to_world = self.rotation.T
        return local_to_world @ self.body_inertia_inverse @ local_to_world.T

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


def resolve_containment_from_sdf(
    body: "RigidBodyState",
    signed_distance: jax.Array,
    normal: jax.Array,
    bounding_radius: jax.Array,
) -> "RigidBodyState":
    """Pushes a rigid body out of a boundary using a signed-distance query.

    Shape-agnostic backstop for the case where no fluid layer separates the body
    from a boundary. Given the boundary's signed distance and outward (fluid-side)
    unit normal evaluated at the body centre of mass, if the body (approximated as
    a sphere of ``bounding_radius``) penetrates the wall (``signed_distance <
    bounding_radius``), the centre is displaced along the normal to just clear it
    and the inward velocity component is removed (inelastic stop). This mirrors the
    signed-distance-field contact resolution SPlisHSPlasH delegates to its rigid
    body engine, and works for any boundary geometry the volume map can represent.

    ``signed_distance`` and ``normal`` are scalars/vectors for the single body.
    """
    if not body.dynamic:
        return body
    dtype = body.position.dtype
    signed_distance = jnp.asarray(signed_distance, dtype=dtype)
    normal = jnp.asarray(normal, dtype=dtype)
    bounding_radius = jnp.asarray(bounding_radius, dtype=dtype)
    normal_len = jnp.linalg.norm(normal)
    unit_normal = normal / jnp.maximum(normal_len, 1.0e-12)
    penetration = bounding_radius - signed_distance
    # Only act when the body penetrates and the normal is well defined.
    active = (penetration > 0.0) & (normal_len > 1.0e-9)
    position = jnp.where(active, body.position + penetration * unit_normal, body.position)
    inward = jnp.dot(body.velocity, unit_normal)
    # Remove the component moving into the wall (inward = negative along normal).
    corrected_velocity = body.velocity - jnp.minimum(inward, 0.0) * unit_normal
    velocity = jnp.where(active, corrected_velocity, body.velocity)
    return body.with_kinematics(position=position, velocity=velocity)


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
