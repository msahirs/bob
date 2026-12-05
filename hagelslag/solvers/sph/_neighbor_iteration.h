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

inline bool hasParticleSampleBoundary(const FluidModelView &fluid) {
  return hasBoundaryData(fluid) && fluid.boundary_representation ==
                                       BoundaryRepresentation::ParticleSamples;
}

inline bool hasVolumeMapBoundary(const FluidModelView &fluid) {
  return hasBoundaryData(fluid) &&
         fluid.boundary_representation == BoundaryRepresentation::VolumeMap;
}

inline bool boundaryNeighborsCountForDeficiency(const FluidModelView &fluid) {
  return hasBoundaryData(fluid) &&
         fluid.boundary_representation ==
             BoundaryRepresentation::ParticleSamples;
}

// slot indexes flattened per-body boundary buffers. For a volume map,
// slot = body * boundary_count + i; for particle samples, slot is the boundary
// particle index j.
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
  if (hasVolumeMapBoundary(fluid))
    return fluid.boundary_body_count;
  if (!hasParticleSampleBoundary(fluid))
    return 0;
  return fluid.neighborhood.boundary_neighbor_offsets[particle + 1] -
         fluid.neighborhood.boundary_neighbor_offsets[particle];
}

inline bool boundaryNeighbor(const FluidModelView &fluid, int64_t particle,
                             int64_t ordinal, int64_t &slot, int64_t &body) {
  if (hasVolumeMapBoundary(fluid)) {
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

// V_b * grad W for one boundary contact, cached by the density pass. `ordinal`
// is the contact's position in particle i's list. Returns null when the cache
// is absent (the differentiable replay before it is filled), so callers fall
// back to evaluating the kernel.
inline const Real *boundaryVolumeGradient(const FluidModelView &fluid,
                                          int64_t i, int64_t ordinal,
                                          int64_t slot) {
  const Real *cache = fluid.neighborhood.boundary_volume_gradient;
  if (cache == nullptr)
    return nullptr;
  const int64_t index =
      hasVolumeMapBoundary(fluid)
          ? slot
          : fluid.neighborhood.boundary_neighbor_offsets[i] + ordinal;
  return cache + 3 * index;
}

// grad Phi_k(x_i) for one boundary contact (Eq. 31), or null when the
// correction is off. Only the boundary pressure force of Eq. (34) may read
// this; see the note in NeighborhoodData for why the density path must not.
inline const Real *correctedBoundaryVolumeGradient(const FluidModelView &fluid,
                                                   int64_t i, int64_t ordinal,
                                                   int64_t slot) {
  const Real *cache = fluid.neighborhood.boundary_volume_gradient_corrected;
  if (cache == nullptr)
    return nullptr;
  const int64_t index =
      hasVolumeMapBoundary(fluid)
          ? slot
          : fluid.neighborhood.boundary_neighbor_offsets[i] + ordinal;
  return cache + 3 * index;
}

// Invokes fn(slot, body) for every active boundary contact of fluid particle i.
// Aligned boundaries store one contact per (body, particle); iterate all
// bodies. Static boundaries use the neighbor search over boundary particles
// (body 0).
template <typename Fn>
inline void forEachBoundaryNeighbor(const FluidModelView &fluid, int64_t i,
                                    Fn &&fn) {
  if (hasVolumeMapBoundary(fluid)) {
    for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
      const int64_t slot = b * fluid.boundary_count + i;
      if (hasValidBoundaryVolume(fluid, slot))
        fn(slot, b);
    }
    return;
  }
  if (!hasParticleSampleBoundary(fluid))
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
