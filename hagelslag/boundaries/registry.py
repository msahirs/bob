from __future__ import annotations

from typing import Callable

from ..runtime.config import DamBreakConfig
from .base import BoundaryModel
from .boundary_model_akinci2012 import BoundaryModelAkinci2012
from .boundary_model_bender2019 import BoundaryModelBender2019


# name -> creator, mirroring SPlisHSPlasH's boundary handling method selection.
# Register a new BoundaryModel here to make it selectable via config.boundary_method.
_BOUNDARY_METHODS: dict[str, Callable[[DamBreakConfig], BoundaryModel]] = {
    "akinci2012": BoundaryModelAkinci2012,
    "bender2019": BoundaryModelBender2019,
}


def create_boundary_model(config: DamBreakConfig) -> BoundaryModel:
    method = str(config.boundary_method).lower()
    creator = _BOUNDARY_METHODS.get(method)
    if creator is None:
        available = ", ".join(sorted(_BOUNDARY_METHODS))
        raise ValueError(f"Unknown boundary_method '{config.boundary_method}'. Available: {available}")
    return creator(config)


def register_boundary_model(name: str, creator: Callable[[DamBreakConfig], BoundaryModel]) -> None:
    _BOUNDARY_METHODS[str(name).lower()] = creator


def available_boundary_methods() -> tuple[str, ...]:
    return tuple(sorted(_BOUNDARY_METHODS))
