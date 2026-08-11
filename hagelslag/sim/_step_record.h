#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct SimulationGradients {
  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;
  std::vector<Real> pressure_multipliers;
  std::vector<Real> divergence_multipliers;
  std::vector<Real> weiler_velocity_difference;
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
  Real gravity[3] = {Real{0}, Real{0}, Real{0}};
};

class StepRecord {
public:
  virtual ~StepRecord() = default;
  StepRecord(const StepRecord &) = delete;
  StepRecord &operator=(const StepRecord &) = delete;

  virtual std::int64_t particleCount() const = 0;
  virtual std::int64_t divergenceIterations() const = 0;
  virtual std::int64_t pressureIterations() const = 0;
  virtual SimulationGradients
  pullback(const Real *position_cotangent,
           const Real *velocity_cotangent) const = 0;

protected:
  StepRecord() = default;
};

} // namespace hagelslag
