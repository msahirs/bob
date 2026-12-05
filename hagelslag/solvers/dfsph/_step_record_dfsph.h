#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/sim/_step_record.h"
#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

namespace hagelslag {

class BoundaryModel;
class ViscosityState;
class VorticityState;

struct DFSPHGradients {
  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;
  std::vector<Real> pressure_multipliers;
  std::vector<Real> divergence_multipliers;
  std::vector<Real> viscosity_history;
  std::vector<Real> vorticity_history;
  std::vector<Real> boundary_positions;
  std::vector<Real> boundary_velocities;
  std::vector<Real> boundary_volumes;
  std::vector<Real> akinci_local_sample_positions;
  std::vector<Real> signed_distance_nodes;
  std::vector<Real> boundary_volume_nodes;
  std::vector<Real> body_positions;
  std::vector<Real> body_velocities;
  std::vector<Real> body_angular_velocities;
  std::vector<Real> body_inverse_masses;
  std::vector<Real> body_world_inverse_inertia;
  std::vector<Real> body_rotations;
  std::vector<Real> boundary_map_support_radii;
  Real viscosity = Real{0};
  Real boundary_viscosity = Real{0};
  Real rest_density = Real{0};
  Real support_radius = Real{0};
  Real time_step_size = Real{0};
  Real weiler_tangential_distance_factor = Real{0};
  Real vorticity_refinement_coefficient = Real{0};
  Real vorticity_kinematic_viscosity = Real{0};
  Real gravity[3] = {Real{0}, Real{0}, Real{0}};
};

class DFSPHStepRecord final : public StepRecord {
public:
  DFSPHStepRecord(const SimulationParameters &simulation_parameters,
                  const DFSPHParameters &solver_parameters,
                  Real time_step_size);
  ~DFSPHStepRecord() override;

  void captureInitialState(const FluidModelView &fluid);
  void capture(const FluidModelView &fluid, const BoundaryModel &boundary_model,
               const SimulationDataDFSPH &simulation_data,
               const VorticityState &vorticity_state,
               const ViscosityState &viscosity_state);
  void complete(std::int64_t divergence_iterations,
                std::int64_t pressure_iterations);

  std::int64_t particleCount() const;
  std::int64_t divergenceIterations() const;
  std::int64_t pressureIterations() const;
  DFSPHGradients pullback(const Real *position_cotangent,
                          const Real *velocity_cotangent) const;

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace hagelslag
