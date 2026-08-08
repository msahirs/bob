#pragma once

#include <cstdint>

#include "Config.h"

namespace hagelslag {

using Real = CompactNSearch::Real;

struct Vector3r {
  Real x;
  Real y;
  Real z;
};

enum class ViscosityMethod : std::int32_t {
  Disabled = 0,
  Standard = 1,
};

// Runtime parameters shared by SPH time-step methods. Method-specific
// parameters belong to their time-step implementation and not in this type.
struct SimulationParameters {
  Real support_radius = Real{0};
  Real rest_density = Real{1000};
  Real viscosity = Real{0};
  Real boundary_viscosity = Real{0};
  Real boundary_contact_tolerance = Real{1.0e-5};
  Real particle_diameter = Real{0};
  Real cfl_factor = Real{0.5};
  Real minimum_time_step_size = Real{0.0001};
  Real maximum_time_step_size = Real{0.005};
  Real gravity[3] = {Real{0}, Real{-9.81}, Real{0}};
  std::int64_t sort_interval = 0;
  ViscosityMethod viscosity_method = ViscosityMethod::Standard;
  std::int64_t maximum_boundary_contact_iterations = 100;
};

} // namespace hagelslag
