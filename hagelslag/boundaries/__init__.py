from .rigid_geometry import BoxGeometry, RigidBodyDefinition, RigidGeometry, SampledVolumeGeometry, VolumeMapData

__all__ = [
    "BoundaryModel",
    "BoundaryModelAkinci2012",
    "Bender2019RuntimeData",
    "BoundaryModelBender2019",
    "create_boundary_model",
    "BoxGeometry",
    "RigidBodyDefinition",
    "RigidGeometry",
    "SampledVolumeGeometry",
    "VolumeMapData",
]


def __getattr__(name: str):
    if name == "BoundaryModel":
        from .base import BoundaryModel

        return BoundaryModel
    if name in {"Bender2019RuntimeData", "BoundaryModelBender2019"}:
        from .boundary_model_bender2019 import (
            Bender2019RuntimeData,
            BoundaryModelBender2019,
        )

        return {
            "Bender2019RuntimeData": Bender2019RuntimeData,
            "BoundaryModelBender2019": BoundaryModelBender2019,
        }[name]
    if name == "BoundaryModelAkinci2012":
        from .boundary_model_akinci2012 import BoundaryModelAkinci2012

        return BoundaryModelAkinci2012
    if name == "create_boundary_model":
        from .registry import create_boundary_model

        return create_boundary_model
    raise AttributeError(name)
