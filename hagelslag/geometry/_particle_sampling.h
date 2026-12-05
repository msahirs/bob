#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/geometry/_signed_distance_geometry.h"

namespace hagelslag {

enum class VolumeSamplingMode : std::int32_t {
  Cubic = 0,
  Staggered = 1,
  HexagonalClosePacked = 2,
};

struct FluidBlock {
  std::shared_ptr<const SignedDistanceGeometry> geometry;
  std::array<Real, 3> spacing{Real{0}, Real{0}, Real{0}};
  // A zero count selects extent-derived placement on that axis.
  std::array<std::int32_t, 3> particle_counts{0, 0, 0};
  std::array<Real, 3> initial_velocity{};
  std::array<Real, 3> initial_angular_velocity{};
  Real particle_diameter = Real{0};
  // Fraction of the particle's lattice cell that its mass represents.
  // SPlisHSPlasH FluidModel::initMasses hardcodes 0.8: "mass is slightly
  // reduced to prevent pressure at the beginning of the simulation". That is a
  // free-surface convenience -- the fluid compacts under gravity until it
  // reaches rest density. A closed, gravity-free domain never compacts, so it
  // would sit permanently at 0.8*rho0, where DFSPH's one-sided density
  // constraint produces no pressure at all. Such scenes must raise this to the
  // value that makes the initial sampling a genuine rest state.
  Real volume_factor = Real{0.8};
  VolumeSamplingMode sampling_mode = VolumeSamplingMode::Cubic;
  bool simulation_2d = false;
};

struct FluidInitialState {
  std::vector<Real> positions;
  std::vector<Real> velocities;
  std::vector<Real> volumes;

  std::int64_t particleCount() const {
    return static_cast<std::int64_t>(volumes.size());
  }
};

class VolumeSampling final {
public:
  static FluidInitialState sample(const FluidBlock &fluid_block);
};

} // namespace hagelslag
