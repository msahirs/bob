from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ViscosityBase:
    """Base for pluggable viscosity models (mirrors SPlisHSPlasH NonPressureForceBase
    for the viscosity category).

    A model maps a scene-facing name to the compiled kernel it selects. ``method_id``
    is the id the C++ non-pressure step dispatches on (see forces/viscosity/_viscosity.cpp
    ``ApplyViscosity``). ``ffi_attrs`` returns the extra attributes the compiled step
    needs for this model (coefficients, etc.), read straight from the config.
    """

    name: str
    method_id: int

    def ffi_attrs(self, config) -> dict[str, float]:
        """Model parameters passed to the compiled non-pressure step."""
        return {}
