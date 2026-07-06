from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P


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
    device: jax.Device
    mesh: Mesh
    particle_sharding: NamedSharding
    replicated_sharding: NamedSharding
    device_count: int

    @classmethod
    def create(cls) -> "JaxExecution":
        devices = jax.devices("cpu")
        if not devices:
            devices = jax.devices()
        mesh_devices = np.asarray(devices[: max(len(devices), 1)], dtype=object)
        mesh = Mesh(mesh_devices, ("particle",), axis_types=(AxisType.Manual,))
        replicated = NamedSharding(mesh, P())
        return cls(
            device=devices[0],
            mesh=mesh,
            particle_sharding=replicated,
            replicated_sharding=replicated,
            device_count=len(devices),
        )

    def put_particles(self, value):
        return jax.device_put(value, self.particle_sharding)

    def put_replicated(self, value):
        return jax.device_put(value, self.replicated_sharding)
