from __future__ import annotations

from ..runtime.config import DamBreakConfig
from .akinci2012 import BoundaryModelAkinci2012
from .base import BoundaryModel
from .bender2019 import BoundaryModelBender2019


def create_boundary_model(config: DamBreakConfig) -> BoundaryModel:
    method = str(config.boundary_method).lower()
    models = {
        "akinci2012": BoundaryModelAkinci2012,
        "bender2019": BoundaryModelBender2019,
    }
    return models[method](config)
