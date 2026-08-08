#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Contiguous neighborhood data owned by Simulation's neighborhood search.
// The topology is discrete; kernel gradients are refreshed by TimeStep after
// each search. This layout is shared by every SPH time-step method.
struct NeighborhoodData {
  const std::int64_t *fluid_neighbor_offsets = nullptr;
  const unsigned int *fluid_neighbor_indices = nullptr;
  const Real *fluid_volume_gradient = nullptr;
  const std::int64_t *boundary_neighbor_offsets = nullptr;
  const unsigned int *boundary_neighbor_indices = nullptr;
  std::int64_t particle_count = 0;
};

struct MutableNeighborhoodData {
  Real *fluid_volume_gradient = nullptr;
};

} // namespace hagelslag
