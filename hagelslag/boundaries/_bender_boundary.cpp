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
    Real xi[3] = {positions[3 * i + 0], positions[3 * i + 1], positions[3 * i + 2]};
    Real vi[3] = {velocities[3 * i + 0], velocities[3 * i + 1], velocities[3 * i + 2]};
    boundary_volumes[i] = Real{0};
    boundary_positions[3 * i + 0] = xi[0];
    boundary_positions[3 * i + 1] = xi[1];
    boundary_positions[3 * i + 2] = xi[2];
    boundary_velocities[3 * i + 0] = Real{0};
    boundary_velocities[3 * i + 1] = Real{0};
    boundary_velocities[3 * i + 2] = Real{0};
    // World-space outward (fluid-side) contact normal, zero unless a valid
    // contact is registered below. Consumed by the rigid-body no-slip contact
    // solver, which needs the surface normal at each fluid<->body contact.
    boundary_normals[3 * i + 0] = Real{0};
    boundary_normals[3 * i + 1] = Real{0};
    boundary_normals[3 * i + 2] = Real{0};
    if (active[i]) {
      Real local[3];
      WorldToLocal(boundary, xi, local);
      int cell_id = -1;
      Real cell_xi[3] = {Real{0}, Real{0}, Real{0}};
      const bool in_map = CellCoordinates(boundary, local, cell_id, cell_xi);
      if (in_map) {
        // The volume map's signed-distance field already encodes solid_inside
        // (BoxVolumeMap negates raw phi at construction), so the sign must not
        // be flipped again here. A positive distance is the fluid side for
        // both a container (solid_inside=false) and a solid body
        // (solid_inside=true).
        const Real dist = QueryFieldAtCell(boundary, boundary.signed_distance_nodes, cell_id, cell_xi);
        // The SDF gradient (the boundary normal) is only needed for particles
        // within the contact band (dist < support_radius) and for tunneled
        // particles (dist <= 0). It costs 6x the 32-node interpolation, so skip
        // it for the deep interior (dist >= support_radius), which is the
        // majority of in-map particles.
        Real grad_local[3] = {Real{0}, Real{0}, Real{0}};
        if (dist < boundary.support_radius) {
          QueryFieldGradientAtCell(boundary, boundary.signed_distance_nodes, cell_id, cell_xi, grad_local);
        }
        if (dist > Real{0} && dist < boundary.support_radius) {
          const Real volume = QueryFieldAtCell(boundary, boundary.volume_nodes, cell_id, cell_xi);
          Real normal[3];
          RotateVectorToWorld(boundary, grad_local, normal);
          const Real normal_len = std::sqrt(Dot3(normal, normal));
          if (volume > Real{0} && std::isfinite(static_cast<double>(volume)) && normal_len > Real{1.0e-9}) {
            normal[0] /= normal_len;
            normal[1] /= normal_len;
            normal[2] /= normal_len;
            const Real d = std::max(dist + Real{0.5} * boundary.particle_radius, Real{2} * boundary.particle_radius);
            boundary_positions[3 * i + 0] = xi[0] - d * normal[0];
            boundary_positions[3 * i + 1] = xi[1] - d * normal[1];
            boundary_positions[3 * i + 2] = xi[2] - d * normal[2];
            boundary_normals[3 * i + 0] = normal[0];
            boundary_normals[3 * i + 1] = normal[1];
            boundary_normals[3 * i + 2] = normal[2];
            BoundaryPointVelocity(boundary, boundary_positions + 3 * i, boundary_velocities + 3 * i);
            boundary_volumes[i] = volume;
            active_boundary_count += 1;
          }
        } else if (dist <= Real{0}) {
          // Particle has tunneled through the boundary in one step (typically
          // a high-velocity splash particle moving farther than the contact
          // band in a single dt). Push it back toward the surface in small
          // steps and kill its velocity -- exactly SPlisHSPlasH's "particle in
          // boundary" fallback in TimeStep::computeVolumeAndBoundaryX:
          //   delta = min(2*particleRadius - dist, 0.1*particleRadius)
          //   position += delta * normal;  velocity = 0
          Real normal[3];
          RotateVectorToWorld(boundary, grad_local, normal);
          const Real normal_len = std::sqrt(Dot3(normal, normal));
          if (normal_len > Real{1.0e-5}) {
            normal[0] /= normal_len;
            normal[1] /= normal_len;
            normal[2] /= normal_len;
            Real delta = Real{2} * boundary.particle_radius - dist;
            delta = std::min(delta, Real{0.1} * boundary.particle_radius);
            xi[0] += delta * normal[0];
            xi[1] += delta * normal[1];
            xi[2] += delta * normal[2];
          }
          vi[0] = vi[1] = vi[2] = Real{0};
          boundary_volumes[i] = Real{0};
          tunneled_count += 1;
        }
      }
      // If the particle is entirely outside the volume map's grid extent
      // (!in_map), SPlisHSPlasH's dist stays at numeric_limits::max() and no
      // correction is applied (their comment: "if dist is
      // numeric_limits<double>::max(), then the particle is not close to the
      // current boundary"). Match that: do nothing here too.
    }
    positions_out[3 * i + 0] = xi[0];
    positions_out[3 * i + 1] = xi[1];
    positions_out[3 * i + 2] = xi[2];
    velocities_out[3 * i + 0] = vi[0];
    velocities_out[3 * i + 1] = vi[1];
    velocities_out[3 * i + 2] = vi[2];
  }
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

}  // namespace hagelslag
