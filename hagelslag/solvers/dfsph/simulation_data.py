from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(slots=True)
class DFSPHSimulationData:
    density_adv: jax.Array
    factors: jax.Array
    pressure_accel: jax.Array
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array

    @classmethod
    def allocate(cls, particle_count: int, dtype: jnp.dtype | None = None) -> "DFSPHSimulationData":
        dtype = jnp.asarray(0.0).dtype if dtype is None else dtype
        np_dtype = np.float64 if jnp.dtype(dtype) == jnp.dtype(jnp.float64) else np.float32
        return cls(
            density_adv=jnp.asarray(np.zeros(particle_count, dtype=np_dtype), dtype=dtype),
            factors=jnp.asarray(np.zeros(particle_count, dtype=np_dtype), dtype=dtype),
            pressure_accel=jnp.asarray(np.zeros((particle_count, 3), dtype=np_dtype), dtype=dtype),
            pressure_rho2=jnp.asarray(np.zeros(particle_count, dtype=np_dtype), dtype=dtype),
            pressure_rho2_v=jnp.asarray(np.zeros(particle_count, dtype=np_dtype), dtype=dtype),
        )

    def reorder(self, order: jax.Array) -> None:
        order = jnp.asarray(order, dtype=jnp.int32)
        self.pressure_rho2 = jnp.take(self.pressure_rho2, order, axis=0)
        self.pressure_rho2_v = jnp.take(self.pressure_rho2_v, order, axis=0)
