from .jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

__all__ = ["DamBreakConfig", "SimulationState"]


def __getattr__(name: str):
    if name == "DamBreakConfig":
        from .config import DamBreakConfig

        return DamBreakConfig
    if name == "SimulationState":
        from .state import SimulationState

        return SimulationState
    raise AttributeError(name)
