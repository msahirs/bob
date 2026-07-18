#include "hagelslag/boundaries/_bender_boundary.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include <omp.h>

namespace hagelslag {
namespace {

inline Real Dot3(const Real* a, const Real* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void WorldToLocal(const BenderBoundaryView& b, const Real* x, Real* local) {
  const Real rel[3] = {x[0] - b.rigid_position[0], x[1] - b.rigid_position[1], x[2] - b.rigid_position[2]};
  local[0] = rel[0] * b.rigid_rotation[0] + rel[1] * b.rigid_rotation[3] + rel[2] * b.rigid_rotation[6];
  local[1] = rel[0] * b.rigid_rotation[1] + rel[1] * b.rigid_rotation[4] + rel[2] * b.rigid_rotation[7];
  local[2] = rel[0] * b.rigid_rotation[2] + rel[1] * b.rigid_rotation[5] + rel[2] * b.rigid_rotation[8];
}

inline void LocalToWorld(const BenderBoundaryView& b, const Real* local, Real* world) {
  world[0] = local[0] * b.rigid_rotation[0] + local[1] * b.rigid_rotation[1] + local[2] * b.rigid_rotation[2] + b.rigid_position[0];
  world[1] = local[0] * b.rigid_rotation[3] + local[1] * b.rigid_rotation[4] + local[2] * b.rigid_rotation[5] + b.rigid_position[1];
  world[2] = local[0] * b.rigid_rotation[6] + local[1] * b.rigid_rotation[7] + local[2] * b.rigid_rotation[8] + b.rigid_position[2];
}

inline Real ShapeValue(int k, Real x, Real y, Real z) {
  const Real x2 = x * x, y2 = y * y, z2 = z * z;
  const Real omx = Real{1} - x, opx = Real{1} + x;
  const Real omy = Real{1} - y, opy = Real{1} + y;
  const Real omz = Real{1} - z, opz = Real{1} + z;
  const Real om3x = Real{1} - Real{3} * x, op3x = Real{1} + Real{3} * x;
  const Real om3y = Real{1} - Real{3} * y, op3y = Real{1} + Real{3} * y;
  const Real om3z = Real{1} - Real{3} * z, op3z = Real{1} + Real{3} * z;
  const Real omx2 = Real{1} - x2, omy2 = Real{1} - y2, omz2 = Real{1} - z2;
  const Real fac = (Real{9} * (x2 + y2 + z2) - Real{19}) / Real{64};
  switch (k) {
    case 0: return fac * omx * omy * omz;
    case 1: return fac * opx * omy * omz;
    case 2: return fac * omx * opy * omz;
    case 3: return fac * opx * opy * omz;
    case 4: return fac * omx * omy * opz;
    case 5: return fac * opx * omy * opz;
    case 6: return fac * omx * opy * opz;
    case 7: return fac * opx * opy * opz;
    case 8: return Real{9} * omx2 * om3x * omy * omz / Real{64};
    case 9: return Real{9} * omx2 * op3x * omy * omz / Real{64};
    case 10: return Real{9} * omx2 * om3x * omy * opz / Real{64};
    case 11: return Real{9} * omx2 * op3x * omy * opz / Real{64};
    case 12: return Real{9} * omx2 * om3x * opy * omz / Real{64};
    case 13: return Real{9} * omx2 * op3x * opy * omz / Real{64};
    case 14: return Real{9} * omx2 * om3x * opy * opz / Real{64};
    case 15: return Real{9} * omx2 * op3x * opy * opz / Real{64};
    case 16: return Real{9} * omy2 * om3y * omx * omz / Real{64};
    case 17: return Real{9} * omy2 * op3y * omx * omz / Real{64};
    case 18: return Real{9} * omy2 * om3y * opx * omz / Real{64};
    case 19: return Real{9} * omy2 * op3y * opx * omz / Real{64};
    case 20: return Real{9} * omy2 * om3y * omx * opz / Real{64};
    case 21: return Real{9} * omy2 * op3y * omx * opz / Real{64};
    case 22: return Real{9} * omy2 * om3y * opx * opz / Real{64};
    case 23: return Real{9} * omy2 * op3y * opx * opz / Real{64};
    case 24: return Real{9} * omz2 * om3z * omx * omy / Real{64};
    case 25: return Real{9} * omz2 * op3z * omx * omy / Real{64};
    case 26: return Real{9} * omz2 * om3z * omx * opy / Real{64};
    case 27: return Real{9} * omz2 * op3z * omx * opy / Real{64};
    case 28: return Real{9} * omz2 * om3z * opx * omy / Real{64};
    case 29: return Real{9} * omz2 * op3z * opx * omy / Real{64};
    case 30: return Real{9} * omz2 * om3z * opx * opy / Real{64};
    default: return Real{9} * omz2 * op3z * opx * opy / Real{64};
  }
}

inline bool CellCoordinates(const BenderBoundaryView& b, const Real* local, int& cell_id, Real* xi) {
  if (local[0] < b.map_domain_min[0] || local[0] > b.map_domain_max[0] ||
      local[1] < b.map_domain_min[1] || local[1] > b.map_domain_max[1] ||
      local[2] < b.map_domain_min[2] || local[2] > b.map_domain_max[2]) {
    return false;
  }
  int mi[3] = {
      std::min(std::max(static_cast<int>(std::floor((local[0] - b.map_domain_min[0]) * b.map_inv_cell_size[0])), 0), b.map_resolution[0] - 1),
      std::min(std::max(static_cast<int>(std::floor((local[1] - b.map_domain_min[1]) * b.map_inv_cell_size[1])), 0), b.map_resolution[1] - 1),
      std::min(std::max(static_cast<int>(std::floor((local[2] - b.map_domain_min[2]) * b.map_inv_cell_size[2])), 0), b.map_resolution[2] - 1),
  };
  cell_id = mi[0] + b.map_resolution[0] * (mi[1] + b.map_resolution[1] * mi[2]);
  const Real sub_min[3] = {
      b.map_domain_min[0] + static_cast<Real>(mi[0]) * b.map_cell_size[0],
      b.map_domain_min[1] + static_cast<Real>(mi[1]) * b.map_cell_size[1],
      b.map_domain_min[2] + static_cast<Real>(mi[2]) * b.map_cell_size[2],
  };
  xi[0] = (Real{2} / b.map_cell_size[0]) * local[0] - (Real{2} * sub_min[0] + b.map_cell_size[0]) / b.map_cell_size[0];
  xi[1] = (Real{2} / b.map_cell_size[1]) * local[1] - (Real{2} * sub_min[1] + b.map_cell_size[1]) / b.map_cell_size[1];
  xi[2] = (Real{2} / b.map_cell_size[2]) * local[2] - (Real{2} * sub_min[2] + b.map_cell_size[2]) / b.map_cell_size[2];
  return true;
}

inline Real QueryFieldAtCell(const BenderBoundaryView& b, const Real* nodes, int cell_id, const Real* xi) {
  const int32_t* cell = b.map_cells + 32 * cell_id;
  Real value = Real{0};
  for (int k = 0; k < 32; ++k) value += nodes[cell[k]] * ShapeValue(k, xi[0], xi[1], xi[2]);
  return value;
}

inline void QueryFieldGradientAtCell(const BenderBoundaryView& b, const Real* nodes, int cell_id, const Real* xi, Real* gradient) {
  const int32_t* cell = b.map_cells + 32 * cell_id;
  const Real eps = std::is_same<Real, double>::value ? Real{1.0e-6} : Real{1.0e-3};
  Real plus[3] = {xi[0], xi[1], xi[2]};
  Real minus[3] = {xi[0], xi[1], xi[2]};
  for (int axis = 0; axis < 3; ++axis) {
    plus[0] = minus[0] = xi[0];
    plus[1] = minus[1] = xi[1];
    plus[2] = minus[2] = xi[2];
    plus[axis] = std::min(Real{1}, xi[axis] + eps);
    minus[axis] = std::max(Real{-1}, xi[axis] - eps);
    const Real denom = std::max(plus[axis] - minus[axis], eps);
    Real value_plus = Real{0};
    Real value_minus = Real{0};
    for (int k = 0; k < 32; ++k) {
      value_plus += nodes[cell[k]] * ShapeValue(k, plus[0], plus[1], plus[2]);
      value_minus += nodes[cell[k]] * ShapeValue(k, minus[0], minus[1], minus[2]);
    }
    gradient[axis] = (value_plus - value_minus) / denom * (Real{2} / b.map_cell_size[axis]);
  }
}

inline void RotateVectorToWorld(const BenderBoundaryView& b, const Real* local, Real* world) {
  world[0] = local[0] * b.rigid_rotation[0] + local[1] * b.rigid_rotation[1] + local[2] * b.rigid_rotation[2];
  world[1] = local[0] * b.rigid_rotation[3] + local[1] * b.rigid_rotation[4] + local[2] * b.rigid_rotation[5];
  world[2] = local[0] * b.rigid_rotation[6] + local[1] * b.rigid_rotation[7] + local[2] * b.rigid_rotation[8];
}

inline void BoundaryPointVelocity(const BenderBoundaryView& b, const Real* x, Real* v) {
  const Real rel[3] = {x[0] - b.rigid_position[0], x[1] - b.rigid_position[1], x[2] - b.rigid_position[2]};
  v[0] = b.rigid_velocity[0] + b.rigid_angular_velocity[1] * rel[2] - b.rigid_angular_velocity[2] * rel[1];
  v[1] = b.rigid_velocity[1] + b.rigid_angular_velocity[2] * rel[0] - b.rigid_angular_velocity[0] * rel[2];
  v[2] = b.rigid_velocity[2] + b.rigid_angular_velocity[0] * rel[1] - b.rigid_angular_velocity[1] * rel[0];
}

// Boundary state of one active fluid particle against one body. The three
// out-slots (each already initialized to the copy-through/zero defaults by the
// caller) are overwritten only when the particle maps into the body's contact
// band or has tunneled. Counter deltas are accumulated into the reduction
// variables. Extracted verbatim from the single-body loop so the single-body
// and batched entry points stay bit-identical.
inline void ProcessBoundaryParticle(
    const BenderBoundaryView& boundary, const Real* xi,
    Real* boundary_position, Real* boundary_volume, Real* boundary_velocity,
    Real* boundary_normal, int64_t& active_boundary_count,
    int64_t& tunneled_count) {
  Real local[3];
  WorldToLocal(boundary, xi, local);
  int cell_id = -1;
  Real cell_xi[3] = {Real{0}, Real{0}, Real{0}};
  if (!CellCoordinates(boundary, local, cell_id, cell_xi)) return;
  // The volume map's signed-distance field already encodes solid_inside
  // (BoxVolumeMap negates raw phi at construction), so the sign must not be
  // flipped again here. A positive distance is the fluid side for both a
  // container (solid_inside=false) and a solid body (solid_inside=true).
  const Real dist =
      QueryFieldAtCell(boundary, boundary.signed_distance_nodes, cell_id, cell_xi);
  // The SDF gradient (the boundary normal) is only needed within the contact
  // band (dist < support_radius) and for tunneled particles (dist <= 0). It
  // costs 6x the 32-node interpolation, so skip it for the deep interior.
  Real grad_local[3] = {Real{0}, Real{0}, Real{0}};
  if (dist < boundary.support_radius) {
    QueryFieldGradientAtCell(
        boundary, boundary.signed_distance_nodes, cell_id, cell_xi, grad_local);
  }
  if (dist > Real{0} && dist < boundary.support_radius) {
    const Real volume =
        QueryFieldAtCell(boundary, boundary.volume_nodes, cell_id, cell_xi);
    Real normal[3];
    RotateVectorToWorld(boundary, grad_local, normal);
    const Real normal_len = std::sqrt(Dot3(normal, normal));
    if (volume > Real{0} && std::isfinite(static_cast<double>(volume)) &&
        normal_len > Real{1.0e-9}) {
      normal[0] /= normal_len;
      normal[1] /= normal_len;
      normal[2] /= normal_len;
      const Real d = std::max(
          dist + Real{0.5} * boundary.particle_radius,
          Real{2} * boundary.particle_radius);
      boundary_position[0] = xi[0] - d * normal[0];
      boundary_position[1] = xi[1] - d * normal[1];
      boundary_position[2] = xi[2] - d * normal[2];
      boundary_normal[0] = normal[0];
      boundary_normal[1] = normal[1];
      boundary_normal[2] = normal[2];
      BoundaryPointVelocity(boundary, boundary_position, boundary_velocity);
      *boundary_volume = volume;
      active_boundary_count += 1;
    }
  } else if (dist <= Real{0}) {
    // Preserve particle momentum and keep a penetrated query coupled to the
    // boundary. Nonpenetration belongs to the interface solve.
    Real normal[3];
    RotateVectorToWorld(boundary, grad_local, normal);
    const Real normal_len = std::sqrt(Dot3(normal, normal));
    if (normal_len > Real{1.0e-5}) {
      normal[0] /= normal_len;
      normal[1] /= normal_len;
      normal[2] /= normal_len;
      const Real volume =
          QueryFieldAtCell(boundary, boundary.volume_nodes, cell_id, cell_xi);
      boundary_position[0] = xi[0] - dist * normal[0];
      boundary_position[1] = xi[1] - dist * normal[1];
      boundary_position[2] = xi[2] - dist * normal[2];
      boundary_normal[0] = normal[0];
      boundary_normal[1] = normal[1];
      boundary_normal[2] = normal[2];
      BoundaryPointVelocity(boundary, boundary_position, boundary_velocity);
      *boundary_volume = std::max(volume, Real{0});
      if (*boundary_volume > Real{0}) active_boundary_count += 1;
    }
    tunneled_count += 1;
  }
  // The map includes eight support radii of padding; out-of-map particles have
  // no kernel interaction with this boundary in the current step.
}

// Writes the copy-through / zeroed defaults for one particle's boundary slot.
inline void DefaultBoundarySlot(
    const Real* xi, Real* boundary_position, Real* boundary_volume,
    Real* boundary_velocity, Real* boundary_normal) {
  *boundary_volume = Real{0};
  boundary_position[0] = xi[0];
  boundary_position[1] = xi[1];
  boundary_position[2] = xi[2];
  boundary_velocity[0] = Real{0};
  boundary_velocity[1] = Real{0};
  boundary_velocity[2] = Real{0};
  boundary_normal[0] = Real{0};
  boundary_normal[1] = Real{0};
  boundary_normal[2] = Real{0};
}

// Extracts body b's single-body view from a batched, offset-indexed batch view.
inline BenderBoundaryView ViewForBody(
    const BenderBoundaryBatchView& batch, int64_t b) {
  BenderBoundaryView v;
  v.rigid_position = batch.rigid_position + 3 * b;
  v.rigid_rotation = batch.rigid_rotation + 9 * b;
  v.rigid_velocity = batch.rigid_velocity + 3 * b;
  v.rigid_angular_velocity = batch.rigid_angular_velocity + 3 * b;
  v.box_min = batch.box_min + 3 * b;
  v.box_max = batch.box_max + 3 * b;
  v.map_domain_min = batch.map_domain_min + 3 * b;
  v.map_domain_max = batch.map_domain_max + 3 * b;
  v.map_resolution = batch.map_resolution + 3 * b;
  v.map_cell_size = batch.map_cell_size + 3 * b;
  v.map_inv_cell_size = batch.map_inv_cell_size + 3 * b;
  v.map_cells = batch.map_cells + 32 * batch.map_cell_offsets[b];
  v.signed_distance_nodes = batch.signed_distance_nodes + batch.node_offsets[b];
  v.volume_nodes = batch.volume_nodes + batch.node_offsets[b];
  v.support_radius = batch.support_radius[b];
  v.particle_radius = batch.particle_radius[b];
  v.map_thickness = batch.map_thickness[b];
  v.solid_inside = batch.solid_inside[b] != 0;
  for (int f = 0; f < 6; ++f) v.closed_faces[f] = batch.closed_faces[6 * b + f] != 0;
  return v;
}

}  // namespace

void ComputeBenderBoundaryState(
    const Real* positions,
    const Real* velocities,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    const BenderBoundaryView& boundary,
    Real* positions_out,
    Real* velocities_out,
    Real* boundary_positions,
    Real* boundary_volumes,
    Real* boundary_velocities,
    Real* boundary_normals,
    Real* diagnostics) {
  const int64_t n = std::min<int64_t>(capacity, active_count);
  int64_t active_boundary_count = 0;
  int64_t tunneled_count = 0;
  const double t0 = omp_get_wtime();
  #pragma omp parallel for reduction(+:active_boundary_count,tunneled_count) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    // Copy through unless corrected below (positions_out may alias positions).
    const Real* xi = positions + 3 * i;
    DefaultBoundarySlot(
        xi, boundary_positions + 3 * i, boundary_volumes + i,
        boundary_velocities + 3 * i, boundary_normals + 3 * i);
    if (active[i]) {
      ProcessBoundaryParticle(
          boundary, xi, boundary_positions + 3 * i, boundary_volumes + i,
          boundary_velocities + 3 * i, boundary_normals + 3 * i,
          active_boundary_count, tunneled_count);
    }
    positions_out[3 * i + 0] = positions[3 * i + 0];
    positions_out[3 * i + 1] = positions[3 * i + 1];
    positions_out[3 * i + 2] = positions[3 * i + 2];
    velocities_out[3 * i + 0] = velocities[3 * i + 0];
    velocities_out[3 * i + 1] = velocities[3 * i + 1];
    velocities_out[3 * i + 2] = velocities[3 * i + 2];
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < capacity; ++i) {
    boundary_volumes[i] = Real{0};
    boundary_positions[3 * i + 0] = positions[3 * i + 0];
    boundary_positions[3 * i + 1] = positions[3 * i + 1];
    boundary_positions[3 * i + 2] = positions[3 * i + 2];
    boundary_velocities[3 * i + 0] = Real{0};
    boundary_velocities[3 * i + 1] = Real{0};
    boundary_velocities[3 * i + 2] = Real{0};
    boundary_normals[3 * i + 0] = Real{0};
    boundary_normals[3 * i + 1] = Real{0};
    boundary_normals[3 * i + 2] = Real{0};
    positions_out[3 * i + 0] = positions[3 * i + 0];
    positions_out[3 * i + 1] = positions[3 * i + 1];
    positions_out[3 * i + 2] = positions[3 * i + 2];
    velocities_out[3 * i + 0] = velocities[3 * i + 0];
    velocities_out[3 * i + 1] = velocities[3 * i + 1];
    velocities_out[3 * i + 2] = velocities[3 * i + 2];
  }
  diagnostics[21] = static_cast<Real>(omp_get_wtime() - t0);
  diagnostics[22] = static_cast<Real>(active_boundary_count);
  diagnostics[23] = static_cast<Real>(tunneled_count);
}

void ComputeBenderBoundaryStateBatched(
    const Real* positions,
    const Real* velocities,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    const BenderBoundaryBatchView& batch,
    Real* positions_out,
    Real* velocities_out,
    Real* boundary_positions,
    Real* boundary_volumes,
    Real* boundary_velocities,
    Real* boundary_normals,
    Real* diagnostics) {
  const int64_t body_count = batch.body_count;
  const int64_t n = std::min<int64_t>(capacity, active_count);
  int64_t active_boundary_count = 0;
  int64_t tunneled_count = 0;
  const double t0 = omp_get_wtime();
  // Fluid state is shared by all bodies, so the copy-through outputs are written
  // once. Only touch the active range; the inactive tail is copied below.
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    positions_out[3 * i + 0] = positions[3 * i + 0];
    positions_out[3 * i + 1] = positions[3 * i + 1];
    positions_out[3 * i + 2] = positions[3 * i + 2];
    velocities_out[3 * i + 0] = velocities[3 * i + 0];
    velocities_out[3 * i + 1] = velocities[3 * i + 1];
    velocities_out[3 * i + 2] = velocities[3 * i + 2];
  }
  // One flat parallel-for over every (body, particle) row keeps all bodies on
  // the same thread pool in a single dispatch. Row (b, i) lands at slot b*N + i,
  // matching the body-major [B*N, .] layout the fluid kernels index.
  const int64_t total = body_count * n;
  #pragma omp parallel for reduction(+:active_boundary_count,tunneled_count) schedule(static)
  for (int64_t row = 0; row < total; ++row) {
    const int64_t b = row / n;
    const int64_t i = row - b * n;
    const int64_t slot = b * capacity + i;
    const Real* xi = positions + 3 * i;
    DefaultBoundarySlot(
        xi, boundary_positions + 3 * slot, boundary_volumes + slot,
        boundary_velocities + 3 * slot, boundary_normals + 3 * slot);
    if (active[i]) {
      const BenderBoundaryView view = ViewForBody(batch, b);
      ProcessBoundaryParticle(
          view, xi, boundary_positions + 3 * slot, boundary_volumes + slot,
          boundary_velocities + 3 * slot, boundary_normals + 3 * slot,
          active_boundary_count, tunneled_count);
    }
  }
  // Inactive tail (i in [n, capacity)) for every body: zeroed boundary slot,
  // fluid state copied through once (b == 0 writes positions_out/velocities_out).
  #pragma omp parallel for schedule(static)
  for (int64_t row = 0; row < body_count * (capacity - n); ++row) {
    const int64_t span = capacity - n;
    const int64_t b = row / span;
    const int64_t i = n + (row - b * span);
    const int64_t slot = b * capacity + i;
    DefaultBoundarySlot(
        positions + 3 * i, boundary_positions + 3 * slot, boundary_volumes + slot,
        boundary_velocities + 3 * slot, boundary_normals + 3 * slot);
    if (b == 0) {
      positions_out[3 * i + 0] = positions[3 * i + 0];
      positions_out[3 * i + 1] = positions[3 * i + 1];
      positions_out[3 * i + 2] = positions[3 * i + 2];
      velocities_out[3 * i + 0] = velocities[3 * i + 0];
      velocities_out[3 * i + 1] = velocities[3 * i + 1];
      velocities_out[3 * i + 2] = velocities[3 * i + 2];
    }
  }
  diagnostics[21] = static_cast<Real>(omp_get_wtime() - t0);
  diagnostics[22] = static_cast<Real>(active_boundary_count);
  diagnostics[23] = static_cast<Real>(tunneled_count);
}

}  // namespace hagelslag
