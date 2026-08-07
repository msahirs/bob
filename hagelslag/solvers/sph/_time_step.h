#pragma once

#include "CompactNSearch.h"
#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Solver-independent stages corresponding to SPlisHSPlasH TimeStep and
// Simulation. Pressure-method data is deliberately absent from this API.
void ComputeDensityAndNeighborhoodData(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    Real* densities,
    Real* gradient_norm_sums,
    Real* neighbor_counts,
    Real* boundary_kernel_sums,
    Real* v_gradW,
    int64_t* v_gradW_offsets,
    unsigned int* neighbor_ids);

void ComputeNonPressureForces(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    const SolverConfig& config,
    Real* accelerations,
    Real* diagnostics);

void UpdateTimeStepCFL(
    const Real* velocities,
    const Real* accelerations,
    const bool* active,
    int64_t active_count,
    const Real* body_velocities,
    const Real* body_angular_velocities,
    const bool* body_dynamic,
    const Real* body_max_distance,
    int64_t body_count,
    Real dt,
    const SolverConfig& config,
    Real* dt_out,
    Real* diagnostics);

void Integrate(
    const Real* positions,
    const Real* velocities,
    const Real* densities,
    const Real* volumes,
    const Real* method_state_a,
    const Real* method_state_b,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    Real dt,
    Real* positions_out,
    Real* velocities_out,
    Real* densities_out,
    Real* volumes_out,
    Real* method_state_a_out,
    Real* method_state_b_out,
    bool* active_out,
    Real* diagnostics,
    bool sim2d);

}  // namespace hagelslag
