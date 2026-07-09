#pragma once

// Pluggable viscosity (non-pressure force) models. Mirrors SPlisHSPlasH's
// Viscosity/ modules behind NonPressureForceBase: the compiled DFSPH step
// dispatches to the selected model by id (config.viscosity_method). Adding a new
// model = add an id + a kernel here and register it on the Python side
// (forces/viscosity/registry.py). id 0 = none, 1 = standard XSPH.

#include "CompactNSearch.h"
#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/solvers/dfsph/_fluid_model.h"

namespace hagelslag {

// Accumulates the selected viscous acceleration into accel[3*i..] (which already
// holds gravity). No-op for method 0. Boundary viscosity is included for models
// that support it.
void ApplyViscosity(
    int64_t method_id,
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    const SolverConfig& config,
    Real* accel);

}  // namespace hagelslag
