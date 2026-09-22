#pragma once

#include <memory>

#include "hagelslag/solvers/sph/_types.h"

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

class Simulation;
class StepRecord;
class ViscosityState;
class ViscosityStateView;
class VorticityState;
class VorticityStateView;

class TimeStep {
public:
  explicit TimeStep(Simulation &simulation) : simulation_(simulation) {}
  virtual ~TimeStep() = default;
  TimeStep(const TimeStep &) = delete;
  TimeStep &operator=(const TimeStep &) = delete;
  virtual void initialize() = 0;
  virtual void step() = 0;
  virtual std::unique_ptr<StepRecord> recordStep() = 0;

protected:
  Simulation &simulation_;
};

// Solver-independent stages corresponding to SPlisHSPlasH TimeStep and
// Simulation. Pressure-method data is deliberately absent from this API.
void computeDensitiesAndNeighborhoodData(const FluidModelView &fluid,
                                         Real *densities, Real *neighbor_counts,
                                         Real *fluid_volume_gradient,
                                         Real *fluid_volume_gradient_scale,
                                         Real *boundary_volume_gradient);

void computeDensitiesAndNeighborhoodDataReplay(const FluidModelView &fluid,
                                               Real *densities,
                                               Real *neighbor_counts,
                                               Real *fluid_volume_gradient,
                                               Real *fluid_volume_gradient_scale,
                                               Real *boundary_volume_gradient);

// As computeDensitiesAndNeighborhoodData, but also assembles the DFSPH factor
// for each particle inside the same traversal, reusing the neighbour row and
// the boundary gradients the density pass has just touched rather than
// streaming them a second time.
//
// This is an optimisation, not a new coupling: computeDFSPHFactor below is
// unchanged and still callable on its own, and the density pass without a
// factor is still the default. Legal because the factor reads only particle
// i's own boundary gradient slots, which the density pass writes earlier in
// the same iteration, and reads no neighbour-indexed value that the density
// pass writes. It is therefore *not* legal when the RKPM gradient correction
// is on, because that inserts a stage which reads fluid.densities[j] for
// neighbours j -- the caller checks this.
void computeDensitiesAndDFSPHFactor(const FluidModelView &fluid,
                                    Real *densities, Real *neighbor_counts,
                                    Real *fluid_volume_gradient,
                                    Real *fluid_volume_gradient_scale,
                                    Real *boundary_volume_gradient,
                                    Real *factors);

void computeNonPressureForces(const FluidModelView &fluid,
                              const SimulationParameters &parameters,
                              Real time_step_size, Real *velocities,
                              VorticityState &vorticity_state,
                              ViscosityState &viscosity_state,
                              Real *accelerations, Real *diagnostics);

void computeNonPressureForcesReplay(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real time_step_size, Real *velocities,
                                    const VorticityStateView &vorticity_state,
                                    const ViscosityStateView &viscosity_state,
                                    Real *accelerations, Real *diagnostics);

void updateTimeStepSizeCFL(const Real *velocities, const Real *accelerations,
                           const bool *active, int64_t active_count,
                           Real maximum_boundary_velocity_squared, Real dt,
                           const SimulationParameters &parameters, Real *dt_out,
                           Real *diagnostics);

void integrate(const Real *positions, const Real *velocities,
               const Real *densities, const Real *volumes, const bool *active,
               int64_t capacity, int64_t active_count, Real dt,
               Real *positions_out, Real *velocities_out, Real *densities_out,
               Real *volumes_out, bool *active_out, Real *diagnostics,
               bool sim2d);

void integrateReplay(const Real *positions, const Real *velocities,
                     const Real *densities, const Real *volumes,
                     const bool *active, int64_t capacity, int64_t active_count,
                     Real dt, Real *positions_out, Real *velocities_out,
                     Real *densities_out, Real *volumes_out, bool *active_out,
                     Real *diagnostics, bool sim2d);

} // namespace hagelslag
