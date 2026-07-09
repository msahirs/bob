from __future__ import annotations

from .base import ViscosityBase


class ViscosityStandard(ViscosityBase):
    """Standard XSPH artificial viscosity (SPlisHSPlasH Viscosity_Standard).

    Uses the fluid/boundary viscosity coefficients from the config. The kernel is
    ApplyStandardViscosity in forces/viscosity/_viscosity.cpp (method id 1).
    """

    def __init__(self) -> None:
        super().__init__(name="standard", method_id=1)

    def ffi_attrs(self, config) -> dict[str, float]:
        return {
            "viscosity": float(config.viscosity),
            "boundary_viscosity": float(config.boundary_viscosity),
        }


class ViscosityNone(ViscosityBase):
    """No viscous force (gravity only). SPlisHSPlasH "None" method (id 0)."""

    def __init__(self) -> None:
        super().__init__(name="none", method_id=0)

    def ffi_attrs(self, config) -> dict[str, float]:
        return {"viscosity": 0.0, "boundary_viscosity": 0.0}
