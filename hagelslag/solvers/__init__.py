__all__ = ["DFSPH", "create_time_step", "register_solver", "available_solvers"]


def __getattr__(name: str):
    if name == "DFSPH":
        from .dfsph import DFSPH

        return DFSPH
    if name in {"create_time_step", "register_solver", "available_solvers"}:
        from . import registry

        return getattr(registry, name)
    raise AttributeError(name)
