#pragma once

// Shared boundary-neighbor iteration helpers, used by the DFSPH time step and
// by pluggable non-pressure force modules (e.g. forces/viscosity). Mirrors the
// forall_boundary_neighbors / forall_volume_maps iteration in SPlisHSPlasH's
// Simulation.h, kept here as inline helpers so every kernel walks boundary
// contacts identically.

#include <cstdint>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

inline bool hasBoundaryData(const FluidModelView &fluid) {
  return fluid.boundary_count > 0 && fluid.boundary_positions != nullptr &&
         fluid.boundary_volumes != nullptr;
}

inline bool hasStaticBoundary(const FluidModelView &fluid) {
  return hasBoundaryData(fluid) && fluid.boundary_representation ==
                                       BoundaryRepresentation::ParticleSamples;
}

inline bool hasAlignedBoundary(const FluidModelView &fluid) {
  return hasBoundaryData(fluid) &&
         fluid.boundary_representation == BoundaryRepresentation::VolumeMap;
}

// slot indexes the flattened per-body boundary buffers: for the aligned
// (Bender) path slot = body * boundary_count + i; for the static (Akinci) path
// there is a single body so slot is just the boundary particle index j.
inline bool hasValidBoundaryVolume(const FluidModelView &fluid, int64_t slot) {
  return slot >= 0 && slot < fluid.boundary_body_count * fluid.boundary_count &&
         fluid.boundary_volumes[slot] > Real{0.0};
}

inline void boundaryDisplacement(const FluidModelView &fluid, int64_t i,
                                 int64_t slot, Real *dx) {
  dx[0] = fluid.positions[3 * i + 0] - fluid.boundary_positions[3 * slot + 0];
  dx[1] = fluid.positions[3 * i + 1] - fluid.boundary_positions[3 * slot + 1];
  dx[2] = fluid.positions[3 * i + 2] - fluid.boundary_positions[3 * slot + 2];
}

inline int64_t boundaryNeighborCount(const FluidModelView &fluid,
                                     int64_t particle) {
  if (hasAlignedBoundary(fluid))
    return fluid.boundary_body_count;
  if (!hasStaticBoundary(fluid))
    return 0;
  return fluid.neighborhood.boundary_neighbor_offsets[particle + 1] -
         fluid.neighborhood.boundary_neighbor_offsets[particle];
}

inline bool boundaryNeighbor(const FluidModelView &fluid, int64_t particle,
                             int64_t ordinal, int64_t &slot, int64_t &body) {
  if (hasAlignedBoundary(fluid)) {
    body = ordinal;
    slot = body * fluid.boundary_count + particle;
  } else {
    const int64_t edge =
        fluid.neighborhood.boundary_neighbor_offsets[particle] + ordinal;
    slot = static_cast<int64_t>(
        fluid.neighborhood.boundary_neighbor_indices[edge]);
    body = fluid.boundary_body_indices == nullptr
               ? int64_t{0}
               : static_cast<int64_t>(fluid.boundary_body_indices[slot]);
  }
  return hasValidBoundaryVolume(fluid, slot);
}

// Invokes fn(slot, body) for every active boundary contact of fluid particle i.
// Aligned boundaries store one contact per (body, particle); iterate all
// bodies. Static boundaries use the neighbor search over boundary particles
// (body 0).
template <typename Fn>
inline void forEachBoundaryNeighbor(const FluidModelView &fluid, int64_t i,
                                    Fn &&fn) {
  if (hasAlignedBoundary(fluid)) {
    for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
      const int64_t slot = b * fluid.boundary_count + i;
      if (hasValidBoundaryVolume(fluid, slot))
        fn(slot, b);
    }
    return;
  }
  if (!hasStaticBoundary(fluid))
    return;
  const int64_t begin = fluid.neighborhood.boundary_neighbor_offsets[i];
  const int64_t end = fluid.neighborhood.boundary_neighbor_offsets[i + 1];
  for (int64_t edge = begin; edge < end; ++edge) {
    const int64_t j = static_cast<int64_t>(
        fluid.neighborhood.boundary_neighbor_indices[edge]);
    if (hasValidBoundaryVolume(fluid, j))
      fn(j, int64_t{0});
  }
}

} // namespace hagelslag
