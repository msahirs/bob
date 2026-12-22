#pragma once

#include <cstdint>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct FluidModelView;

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
  int32_t closed_faces[6] = {1, 1, 1, 1, 1, 1}; // see kFaceClosed
  // The geometry is a known box, so the wall is integrated exactly rather than
  // read from the sampled maps above.
  bool analytic_box = false;
  bool simulation_2d = false;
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
  // [B], ContactGeometryKind. Boxes use the exact wall integral, which needs
  // buildBoxWallTables() to have run.
  const int32_t *contact_geometry_kinds = nullptr;
  bool simulation_2d = false;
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

// The faces of a box near x: for a container one per axis along which
// grad(lambda) points at a closed face, for a solid box one with the normal from
// its closest point. Returns 0 for every other shape and inside a solid box.
int boxWallFaces(const BenderBoundaryBatchView &batch, int64_t body,
                 const Real *x, const Real *gradient, WallFace *faces);
int boxWallFaces(const BenderBoundaryView &boundary, int64_t body,
                 const Real *x, const Real *gradient, WallFace *faces);

// A box wall is impermeable: no particle is moved closer to it than the
// particle's own radius. The density constraint cannot ensure that, because a
// splash particle with few neighbours is below rest density even when it
// touches a wall. Only the part of the normal velocity (relative to the wall)
// that would cross that distance within dt is removed: no bounce, no
// tangential change. Dynamic bodies receive the reaction. Sampled shapes are
// left alone. `parallel` is false for the differentiable replay.
void limitWallApproach(const BenderBoundaryBatchView &batch,
                       const FluidModelView &fluid, Real time_step_size,
                       Real *velocities, bool parallel);

} // namespace hagelslag
