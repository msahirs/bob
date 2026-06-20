from __future__ import annotations

from abc import ABC

import jax
import jax.numpy as jnp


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

    def initialize_fluid_state(self, particle_count: int) -> None:
        del particle_count
