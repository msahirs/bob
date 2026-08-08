#pragma once

// Pluggable viscosity (non-pressure force) models. Mirrors SPlisHSPlasH's
// Viscosity/ modules behind NonPressureForceBase: the compiled DFSPH step
// dispatches to the native method selected by SimulationParameters. A new
// model adds its native enum value and force implementation here.

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Accumulates the selected viscous acceleration into accel[3*i..] (which
// already holds gravity). No-op for method 0. Boundary viscosity is included
// for models that support it.
void applyViscosity(ViscosityMethod method, const FluidModelView &fluid,
                    const SimulationParameters &parameters, Real *accel);

void applyViscositySerial(ViscosityMethod method, const FluidModelView &fluid,
                          const SimulationParameters &parameters, Real *accel);

} // namespace hagelslag
