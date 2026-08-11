#pragma once

#include <cstdint>
#include <memory>

#include "hagelslag/sim/_step_record.h"
#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

namespace hagelslag {

class BoundaryModel;
class ViscosityWeiler2018State;

class DFSPHStepRecord final : public StepRecord {
public:
  DFSPHStepRecord(const SimulationParameters &simulation_parameters,
                  const DFSPHParameters &solver_parameters,
                  Real time_step_size);
  ~DFSPHStepRecord() override;

  void capture(const FluidModelView &fluid, const BoundaryModel &boundary_model,
               const SimulationDataDFSPH &simulation_data,
               const ViscosityWeiler2018State &weiler2018_state);
  void complete(std::int64_t divergence_iterations,
                std::int64_t pressure_iterations);

  std::int64_t particleCount() const override;
  std::int64_t divergenceIterations() const override;
  std::int64_t pressureIterations() const override;
  SimulationGradients pullback(const Real *position_cotangent,
                               const Real *velocity_cotangent) const override;

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace hagelslag
