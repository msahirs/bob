from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax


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
    device_count: int = 1

    @classmethod
    def create(cls) -> "JaxExecution":
        devices = jax.devices("cpu")
        if not devices:
            raise RuntimeError("No JAX CPU device is visible")
        return cls(device=devices[0])

    def put_particles(self, value):
        return jax.device_put(value, self.device)

    def put_replicated(self, value):
        return jax.device_put(value, self.device)
