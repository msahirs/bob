from __future__ import annotations

import os


def configure_jax_runtime_env() -> None:
    """Force the single-device CPU backend before JAX is imported.

    The solver runs on one CPU device; parallelism comes from OpenMP inside the native
    CompactNSearch neighbour search, not from JAX sharding or collectives.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["JAX_NUM_CPU_DEVICES"] = "1"
    # Keep one OpenMP worker on each physical core. The solver's gather loops
    # repeatedly stream the same particle and neighbour arrays; migration
    # between SMT siblings discards that cache locality and makes scaling noisy.
    # Explicit user settings still take precedence.
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")


configure_jax_runtime_env()
