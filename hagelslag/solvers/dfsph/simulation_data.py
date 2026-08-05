from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(slots=True)
class DFSPHSimulationData:
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array

    @classmethod
    def allocate(cls, particle_count: int, dtype: jnp.dtype | None = None) -> "DFSPHSimulationData":
        dtype = jnp.asarray(0.0).dtype if dtype is None else dtype
        return cls(
            pressure_rho2=jnp.zeros(particle_count, dtype=dtype),
            pressure_rho2_v=jnp.zeros(particle_count, dtype=dtype),
        )
