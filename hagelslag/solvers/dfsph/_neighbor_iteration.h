#pragma once

// Shared boundary-neighbor iteration helpers, used by the DFSPH time step and by
// pluggable non-pressure force modules (e.g. forces/viscosity). Mirrors the
// forall_boundary_neighbors / forall_volume_maps iteration in SPlisHSPlasH's
// Simulation.h, kept here as inline helpers so every kernel walks boundary
// contacts identically.

#include <cstdint>

#include "CompactNSearch.h"
#include "hagelslag/solvers/dfsph/_fluid_model.h"

namespace hagelslag {

inline bool HasBoundaryData(const FluidModelView& fluid) {
  return fluid.boundary_count > 0 && fluid.boundary_positions != nullptr && fluid.boundary_volumes != nullptr;
}

inline bool HasStaticBoundary(const FluidModelView& fluid) {
  return HasBoundaryData(fluid) && fluid.boundary_mode == 0;
}

inline bool HasAlignedBoundary(const FluidModelView& fluid) {
  return HasBoundaryData(fluid) && fluid.boundary_mode == 1;
}

// slot indexes the flattened per-body boundary buffers: for the aligned
// (Bender) path slot = body * boundary_count + i; for the static (Akinci) path
// there is a single body so slot is just the boundary particle index j.
inline bool ValidBoundaryVolume(const FluidModelView& fluid, int64_t slot) {
  return slot >= 0 && slot < fluid.boundary_body_count * fluid.boundary_count &&
         fluid.boundary_volumes[slot] > Real{0.0};
}

inline void BoundaryDisplacement(const FluidModelView& fluid, int64_t i, int64_t slot, Real* dx) {
  dx[0] = fluid.positions[3 * i + 0] - fluid.boundary_positions[3 * slot + 0];
  dx[1] = fluid.positions[3 * i + 1] - fluid.boundary_positions[3 * slot + 1];
  dx[2] = fluid.positions[3 * i + 2] - fluid.boundary_positions[3 * slot + 2];
}

// Invokes fn(slot, body) for every active boundary contact of fluid particle i.
// Aligned boundaries store one contact per (body, particle); iterate all bodies.
// Static boundaries use the neighbor search over boundary particles (body 0).
template <typename Fn>
inline void ForEachBoundaryNeighbor(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    int64_t i,
    Fn&& fn) {
  if (HasAlignedBoundary(fluid)) {
    for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
      const int64_t slot = b * fluid.boundary_count + i;
      if (ValidBoundaryVolume(fluid, slot)) fn(slot, b);
    }
    return;
  }
  if (!HasStaticBoundary(fluid)) return;
  auto const& boundary_neighbors = ps.neighbor_list(1, static_cast<unsigned int>(i));
  for (unsigned int j_u : boundary_neighbors) {
    const int64_t j = static_cast<int64_t>(j_u);
    if (ValidBoundaryVolume(fluid, j)) fn(j, int64_t{0});
  }
}

}  // namespace hagelslag
