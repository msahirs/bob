#pragma once

#include <cstdint>

#include "hagelslag/forces/vorticity/_vorticity_parameters.h"
#include "hagelslag/solvers/sph/_real.h"

namespace hagelslag {

struct Vector3r {
  Real x;
  Real y;
  Real z;
};

enum class ViscosityMethod : std::int32_t {
  Disabled = 0,
  Standard = 1,
  Bender2017 = 2,
  Weiler2018 = 3,
  Takahashi2015 = 4,
  Morris1997 = 5,
};

enum class KernelMethod : std::int32_t {
  Cubic = 0,
  PrecomputedCubic = 1,
};

// Runtime parameters shared by SPH time-step methods. Method-specific
// parameters belong to their time-step implementation and not in this type.
struct SimulationParameters {
  Real support_radius = Real{0};
  Real rest_density = Real{1000};
  Real viscosity = Real{0.01};
  Real boundary_viscosity = Real{0};
  Real boundary_contact_tolerance = Real{1.0e-5};
  Real particle_diameter = Real{0};
  Real cfl_factor = Real{0.5};
  Real minimum_time_step_size = Real{0.0001};
  Real maximum_time_step_size = Real{0.005};
  Real gravity[3] = {Real{0}, Real{-9.81}, Real{0}};
  std::int64_t sort_interval = 500;
  ViscosityMethod viscosity_method = ViscosityMethod::Standard;
  KernelMethod kernel_method = KernelMethod::PrecomputedCubic;
  VorticityParameters vorticity;
  std::int64_t maximum_viscosity_iterations = 100;
  Real maximum_viscosity_error = Real{1.0e-2};
  Real weiler_tangential_distance_factor = Real{0.5};
  std::int64_t maximum_boundary_contact_iterations = 100;
  // Linearized RKPM gradient correction (Westhofen, Jeske & Bender, SCA 2023,
  // Eq. 29-31), opt-in and off by default. Applies only to the non-pressure
  // force gradients (viscosity, vorticity) and their boundary contacts; the
  // DFSPH pressure/divergence solve always uses the plain kernel gradient.
  // See hagelslag/solvers/sph/_gradient_correction.h.
  bool gradient_correction_enabled = false;
};

} // namespace hagelslag
