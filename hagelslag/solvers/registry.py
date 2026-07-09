from __future__ import annotations

from typing import Callable

from ..runtime.config import DamBreakConfig


# name -> creator, mirroring SPlisHSPlasH's per-algorithm TimeStep selection.
# Creators are registered lazily (imported on first use) so adding a solver under
# solvers/<name>/ does not import every solver at startup. Register a new solver
# here to make it selectable via config.solver_method.
def _create_dfsph(config: DamBreakConfig):
    from .dfsph import DFSPH

    return DFSPH(config)


_SOLVER_METHODS: dict[str, Callable[[DamBreakConfig], object]] = {
    "dfsph": _create_dfsph,
}


def create_time_step(config: DamBreakConfig):
    method = str(config.solver_method).strip().lower()
    creator = _SOLVER_METHODS.get(method)
    if creator is None:
        available = ", ".join(sorted(_SOLVER_METHODS))
        raise ValueError(f"Unsupported solver_method '{config.solver_method}'. Available: {available}")
    return creator(config)


def register_solver(name: str, creator: Callable[[DamBreakConfig], object]) -> None:
    _SOLVER_METHODS[str(name).strip().lower()] = creator


def available_solvers() -> tuple[str, ...]:
    return tuple(sorted(_SOLVER_METHODS))
