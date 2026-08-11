#pragma once

#include <memory>

#include "hagelslag/solvers/sph/_types.h"

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

class Simulation;
class StepRecord;
class ViscosityBender2017State;
class ViscosityWeiler2018State;
struct ViscosityWeiler2018Workspace;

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
                                         Real *fluid_volume_gradient);

void computeDensitiesAndNeighborhoodDataSerial(const FluidModelView &fluid,
                                               Real *densities,
                                               Real *neighbor_counts,
                                               Real *fluid_volume_gradient);

void computeNonPressureForces(const FluidModelView &fluid,
                              const SimulationParameters &parameters,
                              Real time_step_size,
                              ViscosityBender2017State &bender2017_state,
                              ViscosityWeiler2018State &weiler2018_state,
                              Real *accelerations, Real *diagnostics);

void computeNonPressureForcesSerial(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *target_strain_rates, Real *viscosity_factors,
    Real *viscosity_multipliers,
    const ViscosityWeiler2018Workspace &weiler2018_workspace,
    Real *accelerations, Real *diagnostics);

void updateTimeStepSizeCFL(const Real *velocities, const Real *accelerations,
                           const bool *active, int64_t active_count,
                           const Real *body_velocities,
                           const Real *body_angular_velocities,
                           const bool *body_dynamic,
                           const Real *body_max_distance, int64_t body_count,
                           Real dt, const SimulationParameters &parameters,
                           Real *dt_out, Real *diagnostics);

void integrate(const Real *positions, const Real *velocities,
               const Real *densities, const Real *volumes,
               const Real *method_state_a, const Real *method_state_b,
               const bool *active, int64_t capacity, int64_t active_count,
               Real dt, Real *positions_out, Real *velocities_out,
               Real *densities_out, Real *volumes_out, Real *method_state_a_out,
               Real *method_state_b_out, bool *active_out, Real *diagnostics,
               bool sim2d);

void integrateSerial(const Real *positions, const Real *velocities,
                     const Real *densities, const Real *volumes,
                     const Real *method_state_a, const Real *method_state_b,
                     const bool *active, int64_t capacity, int64_t active_count,
                     Real dt, Real *positions_out, Real *velocities_out,
                     Real *densities_out, Real *volumes_out,
                     Real *method_state_a_out, Real *method_state_b_out,
                     bool *active_out, Real *diagnostics, bool sim2d);

} // namespace hagelslag
