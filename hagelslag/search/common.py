from __future__ import annotations

import jax
import jax.numpy as jnp


def normalize_backend_name(name: str) -> str:
    return str(name).strip().lower().replace("_", "").replace("-", "")


@jax.jit
def morton3_codes(coords: jnp.ndarray) -> jnp.ndarray:
    coords = jnp.asarray(coords, dtype=jnp.uint32)
    x = _split_by_3(coords[:, 0])
    y = _split_by_3(coords[:, 1]) << jnp.uint32(1)
    z = _split_by_3(coords[:, 2]) << jnp.uint32(2)
    return x | y | z


@jax.jit
def _split_by_3(values: jnp.ndarray) -> jnp.ndarray:
    x = values & jnp.uint32(0x000003FF)
    x = (x | (x << jnp.uint32(16))) & jnp.uint32(0x030000FF)
    x = (x | (x << jnp.uint32(8))) & jnp.uint32(0x0300F00F)
    x = (x | (x << jnp.uint32(4))) & jnp.uint32(0x030C30C3)
    x = (x | (x << jnp.uint32(2))) & jnp.uint32(0x09249249)
    return x
