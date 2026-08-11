#pragma once

// Standard viscosity using the stabilized kernel-Laplacian approximation from
// [IOS+14] Markus Ihmsen, Jens Orthmann, Barbara Solenthaler, Andreas Kolb,
// and Matthias Teschner, "SPH Fluids in Computer Graphics," Eurographics
// State of the Art Reports, 2014, doi:10.2312/egst.20141034. This matches
// SPlisHSPlasH's Viscosity_Standard method.

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

void applyViscosityStandard(const FluidModelView &fluid,
                            const SimulationParameters &parameters,
                            Real *acceleration);

void applyViscosityStandardSerial(const FluidModelView &fluid,
                                  const SimulationParameters &parameters,
                                  Real *acceleration);

} // namespace hagelslag
