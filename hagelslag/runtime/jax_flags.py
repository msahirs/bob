from __future__ import annotations

import os


def configure_jax_runtime_env() -> None:
    """Force the single-device CPU backend before JAX is imported.

    The solver runs on one CPU device; parallelism comes from OpenMP inside the native
    CompactNSearch neighbour search, not from JAX sharding or collectives.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["JAX_NUM_CPU_DEVICES"] = "1"


configure_jax_runtime_env()
