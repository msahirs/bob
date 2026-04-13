from __future__ import annotations

from ..runtime.config import DamBreakConfig
from .akinci2012 import BoundaryModelAkinci2012
from .base import BoundaryModel
from .bender2019 import BoundaryModelBender2019


def create_boundary_model(config: DamBreakConfig) -> BoundaryModel:
    method = str(config.boundary_method).lower()
    if method == "akinci2012":
        return BoundaryModelAkinci2012(config)
    if method == "bender2019":
        return BoundaryModelBender2019(config)
    raise ValueError(f"Unsupported boundary_method: {config.boundary_method}")
