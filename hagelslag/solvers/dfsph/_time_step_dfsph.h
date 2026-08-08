#pragma once

#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_time_step.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

class DFSPHStepRecord;

struct DFSPHProjectionParameters {
  std::int64_t maximum_iterations = 100;
  std::int64_t minimum_iterations = 1;
  Real maximum_error_percent = Real{0.1};
  Real relaxation = Real{0.5};
  bool warmstart = true;
};

struct DFSPHParameters {
  std::int64_t maximum_pressure_iterations = 100;
  std::int64_t minimum_pressure_iterations = 2;
  Real maximum_density_error_percent = Real{0.01};
  std::int64_t maximum_divergence_iterations = 100;
  std::int64_t minimum_divergence_iterations = 1;
  Real maximum_divergence_error_percent = Real{0.1};
  Real relaxation = Real{0.5};
  bool pressure_warmstart = true;
  bool divergence_warmstart = true;
};

void computeDFSPHFactor(const FluidModelView &fluid, Real *factors);
void computeDFSPHFactorSerial(const FluidModelView &fluid, Real *factors);

class TimeStepDFSPH final : public TimeStep {
public:
  TimeStepDFSPH(Simulation &simulation, const DFSPHParameters &parameters);
  void initialize() override;
  void step() override;
  std::unique_ptr<StepRecord> recordStep() override;

  SimulationDataDFSPH &simulationData() { return simulation_data_; }
  const SimulationDataDFSPH &simulationData() const { return simulation_data_; }

  static void divergenceSolve(const FluidModelView &fluid,
                              const SimulationDataDFSPHView &simulation_data,
                              Real time_step_size,
                              const DFSPHProjectionParameters &parameters,
                              const Real *neighbor_counts, Real *velocities,
                              Real *divergence_multipliers, Real *diagnostics);

  static void pressureSolve(const FluidModelView &fluid,
                            const SimulationDataDFSPHView &simulation_data,
                            Real time_step_size,
                            const DFSPHProjectionParameters &parameters,
                            Real *velocities, Real *pressure_multipliers,
                            Real *diagnostics);

  // Replays the continuous DFSPH projection with an already-recorded number
  // of Jacobi iterations. Neighbor topology and stopping decisions are
  // discrete; fixed-count replay keeps both outside reverse-mode AD while
  // using the exact same per-particle update equations as the adaptive solve.
  static void divergenceSolveFixedIterations(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, const Real *neighbor_counts,
      std::int64_t iteration_count, Real *velocities,
      Real *divergence_multipliers);

  static void pressureSolveFixedIterations(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, std::int64_t iteration_count,
      Real *velocities, Real *pressure_multipliers);

  static void divergenceSolveFixedIterationsSerial(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, const Real *neighbor_counts,
      std::int64_t iteration_count, Real *velocities,
      Real *divergence_multipliers);

  static void pressureSolveFixedIterationsSerial(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, std::int64_t iteration_count,
      Real *velocities, Real *pressure_multipliers);

private:
  void updateDensityAndFactor();

  DFSPHParameters parameters_;
  SimulationDataDFSPH simulation_data_;
  DFSPHStepRecord *active_step_record_ = nullptr;
};

} // namespace hagelslag
