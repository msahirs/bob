#pragma once

#include "CompactNSearch.h"
#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/sph/_time_step.h"

namespace hagelslag {

void SolveDivergence(
    const FluidModelView& fluid,
    const SimulationDataDFSPHView& data,
    CompactNSearch::PointSet const& ps,
    Real dt,
    const SolverConfig& config,
    const Real* neighbor_counts,
    Real* velocities_out,
    Real* pressure_out,
    Real* diagnostics);

void SolvePressure(
    const FluidModelView& fluid,
    const SimulationDataDFSPHView& data,
    CompactNSearch::PointSet const& ps,
    Real dt,
    const SolverConfig& config,
    Real* velocities_out,
    Real* pressure_out,
    Real* diagnostics);

}  // namespace hagelslag
