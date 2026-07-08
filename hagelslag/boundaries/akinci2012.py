from __future__ import annotations

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .base import BoundaryModel
from .rigid_body import RigidBodyState
from .sample_volumes import compute_boundary_sample_volumes
from .shell import make_boundary_shell


class BoundaryModelAkinci2012(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        dtype = jnp.asarray(0.0).dtype
        rigid_body = RigidBodyState.identity_box(
            jnp.asarray(config.domain_min, dtype=dtype),
            jnp.asarray(config.domain_max, dtype=dtype),
        )
        super().__init__(rigid_body, rigid_body.position.dtype)
        self.config = config
        self._sample_positions = make_boundary_shell(config)
        self._sample_volumes = compute_boundary_sample_volumes(config, self._sample_positions)

    @property
    def sample_positions(self) -> jax.Array:
        return self._sample_positions

    @property
    def sample_volumes(self) -> jax.Array:
        return self._sample_volumes
