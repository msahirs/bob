from .runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

__all__ = [
    "DamBreakConfig",
    "DFSPH",
    "Simulation",
    "SimulationState",
]


def __getattr__(name: str):
    if name == "DamBreakConfig":
        from .runtime.config import DamBreakConfig

        return DamBreakConfig
    if name == "DFSPH":
        from .solvers.dfsph import DFSPH

        return DFSPH
    if name == "Simulation":
        from .simulation import Simulation

        return Simulation
    if name == "SimulationState":
        from .runtime.state import SimulationState

        return SimulationState
    raise AttributeError(name)
