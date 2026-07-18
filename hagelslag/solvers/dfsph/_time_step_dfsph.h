#pragma once

#include "CompactNSearch.h"
#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/solvers/dfsph/_fluid_model.h"
#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"

namespace hagelslag {

// Computes densities + DFSPH factors and, in the same neighbor pass, fills the
// caller-provided CSR storage with V_j*gradW_ij for every fluid-fluid neighbor
// entry (see _fluid_model.h) for reuse by the divergence/pressure solves.
// pair_offsets must hold active_count+1 entries; v_gradW must hold 3*total_pairs
// where total_pairs is the sum of fluid neighbor-list lengths over active
// particles.
void ComputeDensitiesAndFactors(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    Real* densities,
    Real* factors,
    Real* neighbor_counts,
    Real* boundary_kernel_sums,
    Real* v_gradW,
    int64_t* pair_offsets,
    unsigned int* neighbor_ids);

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
    Real dt,
    const SolverConfig& config,
    Real* dt_out,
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

void Integrate(
    const Real* positions,
    const Real* velocities,
    const Real* densities,
    const Real* masses,
    const Real* volumes,
    const Real* factors,
    const Real* pressure_rho2,
    const Real* pressure_rho2_v,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    Real dt,
    Real* positions_out,
    Real* velocities_out,
    Real* densities_out,
    Real* masses_out,
    Real* volumes_out,
    Real* factors_out,
    Real* pressure_out,
    Real* pressure_v_out,
    bool* active_out,
    Real* diagnostics);

}  // namespace hagelslag
