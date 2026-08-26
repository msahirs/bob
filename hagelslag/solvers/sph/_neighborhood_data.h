#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Contiguous topology owned by NeighborhoodSearch plus kernel gradients owned
// by Simulation's shared SPH state and refreshed after each search.
struct NeighborhoodData {
  const std::int64_t *fluid_neighbor_offsets = nullptr;
  const unsigned int *fluid_neighbor_indices = nullptr;
  const Real *fluid_volume_gradient = nullptr;
  const std::int64_t *boundary_neighbor_offsets = nullptr;
  const unsigned int *boundary_neighbor_indices = nullptr;
  // V_b * grad W for every boundary contact, built once per step alongside the
  // fluid gradients. The pressure and divergence solves walk these contacts on
  // every Jacobi iteration; recomputing grad W there costs a square root and a
  // polynomial per contact per iteration for a value that cannot change while
  // the solve runs. SPlisHSPlasH recomputes it too, but its gradW is a table
  // lookup rather than an analytic evaluation.
  //
  // Layout matches boundary_neighbor_offsets for particle samples, and is
  // [body, particle] for a volume map, mirroring the boundary volume buffers.
  const Real *boundary_volume_gradient = nullptr;
  std::int64_t particle_count = 0;
};

struct MutableNeighborhoodData {
  Real *fluid_volume_gradient = nullptr;
  Real *boundary_volume_gradient = nullptr;
};

} // namespace hagelslag
