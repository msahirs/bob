from __future__ import annotations

from dataclasses import dataclass

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec


@dataclass(frozen=True, slots=True)
class JaxExecution:
    mesh: Mesh
    particle_sharding: NamedSharding
    replicated_sharding: NamedSharding

    @classmethod
    def create(cls, requested_device_count: int | None = None) -> "JaxExecution":
        devices = jax.devices("cpu")
        if requested_device_count is not None and requested_device_count > len(devices):
            raise ValueError(
                f"Requested {requested_device_count} JAX CPU devices, but only {len(devices)} are visible. "
                "Set XLA_FLAGS=--xla_force_host_platform_device_count=N before Python starts."
            )
        selected = devices[: requested_device_count or len(devices)]
        mesh = Mesh(selected, ("particle",))
        return cls(
            mesh=mesh,
            particle_sharding=NamedSharding(mesh, PartitionSpec("particle")),
            replicated_sharding=NamedSharding(mesh, PartitionSpec()),
        )

    def put_particles(self, value):
        return jax.device_put(value, self.particle_sharding)

    def put_replicated(self, value):
        return jax.device_put(value, self.replicated_sharding)
