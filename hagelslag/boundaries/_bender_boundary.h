#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct BenderBoundaryView {
  const Real *rigid_position = nullptr;
  const Real *rigid_rotation = nullptr;
  const Real *rigid_velocity = nullptr;
  const Real *rigid_angular_velocity = nullptr;
  const Real *box_min = nullptr;
  const Real *box_max = nullptr;
  const Real *map_domain_min = nullptr;
  const Real *map_domain_max = nullptr;
  const int32_t *map_resolution = nullptr;
  const Real *map_cell_size = nullptr;
  const Real *map_inv_cell_size = nullptr;
  const int32_t *map_cells = nullptr;
  const Real *signed_distance_nodes = nullptr;
  const Real *volume_nodes = nullptr;
  Real support_radius = Real{0};
  Real particle_radius = Real{0};
  Real map_thickness = Real{0};
  bool solid_inside = false;
  bool closed_faces[6] = {true, true, true, true, true, true};
};

// Per-body arrays for a batched boundary update. Fixed-size fields are stacked
// body-major (body b at offset b*stride); the ragged volume-map buffers
// (map_cells, signed_distance_nodes, volume_nodes) are concatenated and indexed
// through the offset arrays. All bodies share the same fluid state and the same
// [B*N, .] output layout, so body b writes rows [b*N, (b+1)*N).
struct BenderBoundaryBatchView {
  int64_t body_count = 0;
  const Real *rigid_position = nullptr;         // [B,3]
  const Real *rigid_rotation = nullptr;         // [B,3,3]
  const Real *rigid_velocity = nullptr;         // [B,3]
  const Real *rigid_angular_velocity = nullptr; // [B,3]
  const Real *box_min = nullptr;                // [B,3]
  const Real *box_max = nullptr;                // [B,3]
  const Real *map_domain_min = nullptr;         // [B,3]
  const Real *map_domain_max = nullptr;         // [B,3]
  const int32_t *map_resolution = nullptr;      // [B,3]
  const Real *map_cell_size = nullptr;          // [B,3]
  const Real *map_inv_cell_size = nullptr;      // [B,3]
  const int32_t *map_cell_offsets = nullptr; // [B+1], in units of 32-int cells
  const int32_t *map_cells = nullptr;        // [sum(cells)*32]
  const int32_t *node_offsets = nullptr;     // [B+1], into node arrays
  const Real *signed_distance_nodes = nullptr; // concatenated
  const Real *volume_nodes = nullptr;          // concatenated
  const Real *support_radius = nullptr;        // [B]
  const Real *particle_radius = nullptr;       // [B]
  const Real *map_thickness = nullptr;         // [B]
  const int32_t *solid_inside = nullptr;       // [B]
  const int32_t *closed_faces = nullptr;       // [B,6]
};

// Runs the boundary update for every body in one call. Only the contact point
// and volume are materialized per fluid particle. Rigid point velocities are
// evaluated from the small body kinematics arrays where they are consumed.
void computeBenderBoundaryStateBatched(
    const Real *positions, const Real *velocities, const bool *active,
    int64_t capacity, int64_t active_count,
    const BenderBoundaryBatchView &batch, Real *positions_out,
    Real *velocities_out, Real *boundary_positions, Real *boundary_volumes,
    Real *boundary_velocities, Real *boundary_surface_distances,
    Real *diagnostics);

void computeBenderBoundaryStateBatchedReplay(
    Real *positions, Real *velocities, const bool *active, int64_t capacity,
    int64_t active_count, const BenderBoundaryBatchView &batch,
    Real *boundary_positions, Real *boundary_volumes,
    Real *boundary_velocities, Real *boundary_surface_distances,
    Real *diagnostics);

} // namespace hagelslag
