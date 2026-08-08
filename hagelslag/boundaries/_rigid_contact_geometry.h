#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

enum class NativeContactGeometryKind : int32_t {
  kBox = 0,
  kCubicSignedDistance = 1,
  kInteriorBox = 2,
};

struct NativeContactGeometryView {
  NativeContactGeometryKind kind;
  const Real *local_min;
  const Real *local_max;
  const int32_t *closed_faces;
  const Real *map_domain_min;
  const Real *map_domain_max;
  const int32_t *map_resolution;
  const Real *map_cell_size;
  const Real *map_inv_cell_size;
  const int32_t *map_cells;
  const Real *signed_distance_nodes;
};

struct NativePairContact {
  Real gap;
  Real normal[3];
  int32_t point_count;
  Real points[4][3];
};

// Returns false only when a sampled signed-distance query lies outside its
// declared map. `normal_local` points from the geometry toward the query point.
bool QuerySignedDistanceAndNormal(const NativeContactGeometryView &geometry,
                                  const Real *local_point,
                                  const Real *preferred_normal_local,
                                  Real normal_tolerance, Real *distance,
                                  Real *normal_local);

// Queries an analytic primitive-pair contact when both geometry providers
// support one.  The contact normal points from target toward source.  The
// caller uses the same result for geometry certification and impulse-row
// linearisation, so the main solver need not know primitive kinds.
bool QueryPrimitivePair(const NativeContactGeometryView &source,
                        const NativeContactGeometryView &target,
                        const Real *source_position,
                        const Real *source_rotation,
                        const Real *target_position,
                        const Real *target_rotation, NativePairContact *result);

} // namespace hagelslag
