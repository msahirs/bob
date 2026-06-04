from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec


def configure_compilation_cache(cache_dir: str | None, min_compile_time_secs: float) -> None:
    if cache_dir is None:
        # Leave global/default JAX cache settings untouched when no explicit
        # project cache directory is requested.
        return
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_compilation_cache", True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))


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
        selected = np.asarray(devices[: requested_device_count or len(devices)], dtype=object)
        mesh = Mesh(selected, ("particle",), axis_types=(AxisType.Auto,))
        jax.set_mesh(mesh)
        return cls(
            mesh=mesh,
            particle_sharding=NamedSharding(mesh, PartitionSpec("particle")),
            replicated_sharding=NamedSharding(mesh, PartitionSpec()),
        )

    def put_particles(self, value):
        if self.mesh.size == 1:
            return jax.device_put(value)
        return jax.device_put(value, self.particle_sharding)

    def put_replicated(self, value):
        if self.mesh.size == 1:
            return jax.device_put(value)
        return jax.device_put(value, self.replicated_sharding)
