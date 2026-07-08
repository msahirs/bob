#pragma once

#include <cstdint>

namespace hagelslag {

struct FluidModelView {
  const Real* positions = nullptr;
  const Real* velocities = nullptr;
  const Real* densities = nullptr;
  const Real* volumes = nullptr;
  const bool* active = nullptr;
  const Real* boundary_positions = nullptr;
  const Real* boundary_velocities = nullptr;
  const Real* boundary_volumes = nullptr;
  int64_t capacity = 0;
  int64_t active_count = 0;
  int64_t boundary_count = 0;
  int64_t boundary_mode = 0;
  Real density0 = 1000.0f;
  Real support_radius = 0.0f;
};

}  // namespace hagelslag
