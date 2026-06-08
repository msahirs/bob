from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp


@dataclass(slots=True)
class BoundaryInteractionData:
    owner: jax.Array
    ptr: jax.Array
    sample_positions: jax.Array
    sample_volumes: jax.Array
    pair_velocities: jax.Array
    displacements: jax.Array
    dist2: jax.Array


def _empty_boundary_interactions(
    particle_count: int,
    buffers: object,
    dtype: jnp.dtype | None = None,
) -> BoundaryInteractionData:
    dtype = dtype if dtype is not None else getattr(getattr(buffers, "boundary_displacements_buf", None), "dtype", jnp.asarray(0.0).dtype)
    return BoundaryInteractionData(
        owner=jnp.empty(0, dtype=jnp.int32),
        ptr=jnp.zeros(particle_count + 1, dtype=jnp.int32),
        sample_positions=jnp.empty((0, 3), dtype=dtype),
        sample_volumes=jnp.empty(0, dtype=dtype),
        pair_velocities=jnp.empty((0, 3), dtype=dtype),
        displacements=jnp.empty((0, 3), dtype=dtype),
        dist2=jnp.empty(0, dtype=dtype),
    )


@partial(jax.jit, static_argnames=("owner_count",))
def _pack_pairs_by_owner(owner: jax.Array, neighbor: jax.Array, owner_count: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    owner = jnp.asarray(owner, dtype=jnp.int32)
    neighbor = jnp.asarray(neighbor, dtype=jnp.int32)
    order = jnp.argsort(owner, stable=True)
    owner_grouped = owner[order]
    neighbor_grouped = neighbor[order]
    counts = jnp.bincount(owner_grouped, length=owner_count)
    ptr = jnp.concatenate((jnp.zeros(1, dtype=jnp.int32), jnp.cumsum(counts).astype(jnp.int32)))
    return owner_grouped, neighbor_grouped, ptr


class BoundaryModel(ABC):
    def __init__(self, rigid_body: object, dtype: jnp.dtype | None = None) -> None:
        self.rigid_body = rigid_body
        self.dtype = dtype if dtype is not None else getattr(getattr(rigid_body, "position", None), "dtype", jnp.asarray(0.0).dtype)

    @property
    def sample_positions(self) -> jax.Array:
        return jnp.empty((0, 3), dtype=self.dtype)

    @property
    def sample_volumes(self) -> jax.Array:
        return jnp.empty(0, dtype=self.dtype)

    def reset(self) -> None:
        return None

    def initialize_fluid_state(self, particle_count: int) -> None:
        del particle_count

    def prepare_boundary_interactions(
        self,
        fluid_positions: jax.Array,
        boundary_owner: jax.Array,
        boundary_neighbor: jax.Array,
        particle_count: int,
        buffers: object,
    ) -> BoundaryInteractionData:
        if boundary_owner.size == 0:
            return _empty_boundary_interactions(particle_count, buffers, self.dtype)

        owner_grouped, neighbor_grouped, ptr = _pack_pairs_by_owner(boundary_owner, boundary_neighbor, particle_count)
        sample_positions = self.sample_positions[neighbor_grouped]
        sample_volumes = self.sample_volumes[neighbor_grouped]
        displacements = jnp.asarray(fluid_positions)[owner_grouped] - sample_positions
        pair_velocities = self.rigid_body.point_velocity(sample_positions)
        dist2 = jnp.einsum("ij,ij->i", displacements, displacements)
        return BoundaryInteractionData(
            owner=owner_grouped,
            ptr=ptr,
            sample_positions=sample_positions,
            sample_volumes=sample_volumes,
            pair_velocities=pair_velocities,
            displacements=displacements,
            dist2=dist2,
        )

    def point_velocities(self, points: jax.Array) -> jax.Array:
        return self.rigid_body.point_velocity(points)

    @abstractmethod
    def update_for_fluid(self, positions: jax.Array, velocities: jax.Array) -> None:
        ...
