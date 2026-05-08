from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(slots=True)
class DFSPHSimulationData:
    density_adv: jax.Array
    factors: jax.Array
    pressure_accel: jax.Array
    pressure_rho2: jax.Array
    pressure_rho2_v: jax.Array

    @classmethod
    def allocate(cls, particle_count: int, dtype: jnp.dtype = jnp.float32) -> "DFSPHSimulationData":
        return cls(
            density_adv=jnp.zeros(particle_count, dtype=dtype),
            factors=jnp.zeros(particle_count, dtype=dtype),
            pressure_accel=jnp.zeros((particle_count, 3), dtype=dtype),
            pressure_rho2=jnp.zeros(particle_count, dtype=dtype),
            pressure_rho2_v=jnp.zeros(particle_count, dtype=dtype),
        )

    def reorder(self, order: jax.Array) -> None:
        order = jnp.asarray(order, dtype=jnp.int32)
        self.density_adv = jnp.take(self.density_adv, order, axis=0)
        self.factors = jnp.take(self.factors, order, axis=0)
        self.pressure_accel = jnp.take(self.pressure_accel, order, axis=0)
        self.pressure_rho2 = jnp.take(self.pressure_rho2, order, axis=0)
        self.pressure_rho2_v = jnp.take(self.pressure_rho2_v, order, axis=0)
