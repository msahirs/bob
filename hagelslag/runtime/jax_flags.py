from __future__ import annotations

import os


def configure_jax_runtime_env() -> None:
    """Set JAX process-wide CPU/distributed flags before the backend is imported."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["JAX_CPU_COLLECTIVES_IMPLEMENTATION"] = "mpi"
    os.environ.setdefault("MPI4JAX_NO_WARN_JAX_VERSION", "1")
    if "JAX_NUM_CPU_DEVICES" in os.environ:
        return
    requested = os.environ.get("HAGELSLAG_JAX_CPU_DEVICES")
    if requested:
        os.environ["JAX_NUM_CPU_DEVICES"] = requested
        return
    os.environ["JAX_NUM_CPU_DEVICES"] = "1"


configure_jax_runtime_env()
