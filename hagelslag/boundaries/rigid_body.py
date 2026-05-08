from __future__ import annotations

from dataclasses import dataclass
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

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (self.position, self.rotation, self.velocity, self.angular_velocity), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "RigidBodyState":
        del aux_data
        return cls(position=children[0], rotation=children[1], velocity=children[2], angular_velocity=children[3])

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
