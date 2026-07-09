from __future__ import annotations

from typing import Callable

from .base import ViscosityBase
from .standard import ViscosityNone, ViscosityStandard


# name -> creator, mirroring Simulation::addViscosityMethod. Register a new model
# here (plus its C++ method_id branch in _viscosity.cpp) to make it selectable via
# config.viscosity_method.
_VISCOSITY_METHODS: dict[str, Callable[[], ViscosityBase]] = {
    "none": ViscosityNone,
    "standard": ViscosityStandard,
}


def create_viscosity(name: str) -> ViscosityBase:
    key = str(name).lower()
    creator = _VISCOSITY_METHODS.get(key)
    if creator is None:
        available = ", ".join(sorted(_VISCOSITY_METHODS))
        raise ValueError(f"Unknown viscosity_method '{name}'. Available: {available}")
    return creator()


def register_viscosity(name: str, creator: Callable[[], ViscosityBase]) -> None:
    _VISCOSITY_METHODS[str(name).lower()] = creator


def available_viscosity_methods() -> tuple[str, ...]:
    return tuple(sorted(_VISCOSITY_METHODS))
