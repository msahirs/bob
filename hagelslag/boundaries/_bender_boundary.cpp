#include "hagelslag/boundaries/_bender_boundary.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/boundaries/_box_wall_integral.h"
#include "hagelslag/boundaries/_rigid_vec3.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {
namespace {

inline void WorldToLocal(const BenderBoundaryView &b, const Real *x,
                         Real *local) {
  const Real rel[3] = {x[0] - b.rigid_position[0], x[1] - b.rigid_position[1],
                       x[2] - b.rigid_position[2]};
  local[0] = rel[0] * b.rigid_rotation[0] + rel[1] * b.rigid_rotation[3] +
             rel[2] * b.rigid_rotation[6];
  local[1] = rel[0] * b.rigid_rotation[1] + rel[1] * b.rigid_rotation[4] +
             rel[2] * b.rigid_rotation[7];
  local[2] = rel[0] * b.rigid_rotation[2] + rel[1] * b.rigid_rotation[5] +
             rel[2] * b.rigid_rotation[8];
}

// Discregrid evaluates the cubic Lagrange functions and their derivatives
// together.  Keep the exact same basis here and carry its three derivatives
// through the expression, instead of approximating the SDF normal by six
// clamped interpolations.
struct ShapeCoordinate {
  Real value;
  Real derivative[3];

  ShapeCoordinate(Real v = Real{0})
      : value(v), derivative{Real{0}, Real{0}, Real{0}} {}
  static ShapeCoordinate Seed(Real value, int axis) {
    ShapeCoordinate result(value);
    result.derivative[axis] = Real{1};
    return result;
  }
};

inline ShapeCoordinate operator+(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value + b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a.derivative[axis] + b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator-(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value - b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a.derivative[axis] - b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator-(Real a, const ShapeCoordinate &b) {
  return ShapeCoordinate(a) - b;
}
inline ShapeCoordinate operator+(Real a, const ShapeCoordinate &b) {
  return ShapeCoordinate(a) + b;
}
inline ShapeCoordinate operator*(const ShapeCoordinate &a,
                                 const ShapeCoordinate &b) {
  ShapeCoordinate result(a.value * b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] =
        a.derivative[axis] * b.value + a.value * b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator*(Real a, const ShapeCoordinate &b) {
  ShapeCoordinate result(a * b.value);
  for (int axis = 0; axis < 3; ++axis)
    result.derivative[axis] = a * b.derivative[axis];
  return result;
}
inline ShapeCoordinate operator/(const ShapeCoordinate &a, Real b) {
  return (Real{1} / b) * a;
}

template <typename Scalar>
inline Scalar ShapeValue(int k, Scalar x, Scalar y, Scalar z) {
  const Scalar x2 = x * x, y2 = y * y, z2 = z * z;
  const Scalar omx = Real{1} - x, opx = Real{1} + x;
  const Scalar omy = Real{1} - y, opy = Real{1} + y;
  const Scalar omz = Real{1} - z, opz = Real{1} + z;
  const Scalar om3x = Real{1} - Real{3} * x, op3x = Real{1} + Real{3} * x;
  const Scalar om3y = Real{1} - Real{3} * y, op3y = Real{1} + Real{3} * y;
  const Scalar om3z = Real{1} - Real{3} * z, op3z = Real{1} + Real{3} * z;
  const Scalar omx2 = Real{1} - x2, omy2 = Real{1} - y2, omz2 = Real{1} - z2;
  const Scalar fac = (Real{9} * (x2 + y2 + z2) - Real{19}) / Real{64};
  switch (k) {
  case 0:
    return fac * omx * omy * omz;
  case 1:
    return fac * opx * omy * omz;
  case 2:
    return fac * omx * opy * omz;
  case 3:
    return fac * opx * opy * omz;
  case 4:
    return fac * omx * omy * opz;
  case 5:
    return fac * opx * omy * opz;
  case 6:
    return fac * omx * opy * opz;
  case 7:
    return fac * opx * opy * opz;
  case 8:
    return Real{9} * omx2 * om3x * omy * omz / Real{64};
  case 9:
    return Real{9} * omx2 * op3x * omy * omz / Real{64};
  case 10:
    return Real{9} * omx2 * om3x * omy * opz / Real{64};
  case 11:
    return Real{9} * omx2 * op3x * omy * opz / Real{64};
  case 12:
    return Real{9} * omx2 * om3x * opy * omz / Real{64};
  case 13:
    return Real{9} * omx2 * op3x * opy * omz / Real{64};
  case 14:
    return Real{9} * omx2 * om3x * opy * opz / Real{64};
  case 15:
    return Real{9} * omx2 * op3x * opy * opz / Real{64};
  case 16:
    return Real{9} * omy2 * om3y * omx * omz / Real{64};
  case 17:
    return Real{9} * omy2 * op3y * omx * omz / Real{64};
  case 18:
    return Real{9} * omy2 * om3y * opx * omz / Real{64};
  case 19:
    return Real{9} * omy2 * op3y * opx * omz / Real{64};
  case 20:
    return Real{9} * omy2 * om3y * omx * opz / Real{64};
  case 21:
    return Real{9} * omy2 * op3y * omx * opz / Real{64};
  case 22:
    return Real{9} * omy2 * om3y * opx * opz / Real{64};
  case 23:
    return Real{9} * omy2 * op3y * opx * opz / Real{64};
  case 24:
    return Real{9} * omz2 * om3z * omx * omy / Real{64};
  case 25:
    return Real{9} * omz2 * op3z * omx * omy / Real{64};
  case 26:
    return Real{9} * omz2 * om3z * omx * opy / Real{64};
  case 27:
    return Real{9} * omz2 * op3z * omx * opy / Real{64};
  case 28:
    return Real{9} * omz2 * om3z * opx * omy / Real{64};
  case 29:
    return Real{9} * omz2 * op3z * opx * omy / Real{64};
  case 30:
    return Real{9} * omz2 * om3z * opx * opy / Real{64};
  default:
    return Real{9} * omz2 * op3z * opx * opy / Real{64};
  }
}

inline bool CellCoordinates(const BenderBoundaryView &b, const Real *local,
                            int &cell_id, Real *xi) {
  if (local[0] < b.map_domain_min[0] || local[0] > b.map_domain_max[0] ||
      local[1] < b.map_domain_min[1] || local[1] > b.map_domain_max[1] ||
      local[2] < b.map_domain_min[2] || local[2] > b.map_domain_max[2]) {
    return false;
  }
  int mi[3] = {
      std::min(std::max(static_cast<int>(
                            std::floor((local[0] - b.map_domain_min[0]) *
                                       b.map_inv_cell_size[0])),
                        0),
               b.map_resolution[0] - 1),
      std::min(std::max(static_cast<int>(
                            std::floor((local[1] - b.map_domain_min[1]) *
                                       b.map_inv_cell_size[1])),
                        0),
               b.map_resolution[1] - 1),
      std::min(std::max(static_cast<int>(
                            std::floor((local[2] - b.map_domain_min[2]) *
                                       b.map_inv_cell_size[2])),
                        0),
               b.map_resolution[2] - 1),
  };
  cell_id = mi[0] + b.map_resolution[0] * (mi[1] + b.map_resolution[1] * mi[2]);
  const Real sub_min[3] = {
      b.map_domain_min[0] + static_cast<Real>(mi[0]) * b.map_cell_size[0],
      b.map_domain_min[1] + static_cast<Real>(mi[1]) * b.map_cell_size[1],
      b.map_domain_min[2] + static_cast<Real>(mi[2]) * b.map_cell_size[2],
  };
  xi[0] = (Real{2} / b.map_cell_size[0]) * local[0] -
          (Real{2} * sub_min[0] + b.map_cell_size[0]) / b.map_cell_size[0];
  xi[1] = (Real{2} / b.map_cell_size[1]) * local[1] -
          (Real{2} * sub_min[1] + b.map_cell_size[1]) / b.map_cell_size[1];
  xi[2] = (Real{2} / b.map_cell_size[2]) * local[2] -
          (Real{2} * sub_min[2] + b.map_cell_size[2]) / b.map_cell_size[2];
  return true;
}

inline Real QueryFieldAtCell(const BenderBoundaryView &b, const Real *nodes,
                             int cell_id, const Real *xi) {
  const int32_t *cell = b.map_cells + 32 * cell_id;
  Real value = Real{0};
  for (int k = 0; k < 32; ++k)
    value += nodes[cell[k]] * ShapeValue(k, xi[0], xi[1], xi[2]);
  return value;
}

inline void QueryFieldGradientAtCell(const BenderBoundaryView &b,
                                     const Real *nodes, int cell_id,
                                     const Real *xi, Real *gradient) {
  const int32_t *cell = b.map_cells + 32 * cell_id;
  const ShapeCoordinate x = ShapeCoordinate::Seed(xi[0], 0);
  const ShapeCoordinate y = ShapeCoordinate::Seed(xi[1], 1);
  const ShapeCoordinate z = ShapeCoordinate::Seed(xi[2], 2);
  gradient[0] = gradient[1] = gradient[2] = Real{0};
  for (int k = 0; k < 32; ++k) {
    const ShapeCoordinate shape = ShapeValue(k, x, y, z);
    for (int axis = 0; axis < 3; ++axis) {
      gradient[axis] += nodes[cell[k]] * shape.derivative[axis] *
                        (Real{2} / b.map_cell_size[axis]);
    }
  }
}

inline void RotateVectorToWorld(const BenderBoundaryView &b, const Real *local,
                                Real *world) {
  world[0] = local[0] * b.rigid_rotation[0] + local[1] * b.rigid_rotation[1] +
             local[2] * b.rigid_rotation[2];
  world[1] = local[0] * b.rigid_rotation[3] + local[1] * b.rigid_rotation[4] +
             local[2] * b.rigid_rotation[5];
  world[2] = local[0] * b.rigid_rotation[6] + local[1] * b.rigid_rotation[7] +
             local[2] * b.rigid_rotation[8];
}

inline void BoundaryPointVelocity(const BenderBoundaryView &b, const Real *x,
                                  Real *v) {
  const Real rel[3] = {x[0] - b.rigid_position[0], x[1] - b.rigid_position[1],
                       x[2] - b.rigid_position[2]};
  v[0] = b.rigid_velocity[0] + b.rigid_angular_velocity[1] * rel[2] -
         b.rigid_angular_velocity[2] * rel[1];
  v[1] = b.rigid_velocity[1] + b.rigid_angular_velocity[2] * rel[0] -
         b.rigid_angular_velocity[0] * rel[2];
  v[2] = b.rigid_velocity[2] + b.rigid_angular_velocity[0] * rel[1] -
         b.rigid_angular_velocity[1] * rel[0];
}

// Recovery for a particle that has tunneled into the solid. Mirrors SPlisHSPlasH
// TimeStep::computeVolumeAndBoundaryX's animateParticle recovery: drop the
// boundary coupling for this step and walk the particle back out along the
// surface normal in small steps.
//
// The coupling MUST be dropped rather than kept. The contact point for a
// penetrated particle would be xi - dist*n, which for dist <= 0 lies on the
// *fluid* side of xi, so xi - xj points into the solid and the pressure
// acceleration -p_i*V_j*gradW then drives the particle further in -- a
// penetrated particle could never recover.
inline void RecoverTunneledParticle(const BenderBoundaryView &boundary,
                                    const Real *xi, const Real *grad_local,
                                    Real dist, Real *boundary_volume,
                                    Real *position_out, Real *velocity_out,
                                    int64_t &tunneled_count) {
  Real normal[3];
  RotateVectorToWorld(boundary, grad_local, normal);
  const Real normal_len = std::sqrt(Dot3(normal, normal));
  if (normal_len > Real{1.0e-5}) {
    normal[0] /= normal_len;
    normal[1] /= normal_len;
    normal[2] /= normal_len;
    Real delta = Real{2} * boundary.particle_radius - dist;
    delta = std::min(delta, Real{0.1} * boundary.particle_radius);
    position_out[0] = xi[0] + delta * normal[0];
    position_out[1] = xi[1] + delta * normal[1];
    position_out[2] = xi[2] + delta * normal[2];
    velocity_out[0] = velocity_out[1] = velocity_out[2] = Real{0};
  }
  *boundary_volume = Real{0};
  tunneled_count += 1;
}

// Signed distance to a box wall, positive on the fluid side, and its gradient,
// both in the body frame.
inline Real BoxSignedDistance(const BenderBoundaryView &b, const Real *local,
                              Real *gradient) {
  Real penetration[3] = {Real{0}, Real{0}, Real{0}};
  Real penetration_squared = Real{0};
  Real nearest = std::numeric_limits<Real>::infinity();
  int nearest_face = -1;
  for (int face = 0; face < 6; ++face) {
    if (b.closed_faces[face] != kFaceClosed)
      continue;
    const int axis = face / 2;
    const Real inward = face % 2 == 0 ? Real{1} : Real{-1};
    const Real depth =
        inward *
        (local[axis] - (face % 2 == 0 ? b.box_min[axis] : b.box_max[axis]));
    if (depth < nearest) {
      nearest = depth;
      nearest_face = face;
    }
    if (depth < Real{0}) {
      penetration[axis] = -inward * depth;
      penetration_squared += depth * depth;
    }
  }
  gradient[0] = gradient[1] = gradient[2] = Real{0};
  Real distance = nearest;
  if (penetration_squared > Real{0}) {
    const Real length = std::sqrt(penetration_squared);
    distance = -length;
    for (int axis = 0; axis < 3; ++axis)
      gradient[axis] = penetration[axis] / length;
  } else if (nearest_face >= 0) {
    gradient[nearest_face / 2] = nearest_face % 2 == 0 ? Real{1} : Real{-1};
  }
  distance -= b.map_thickness;
  if (b.solid_inside) {
    for (int axis = 0; axis < 3; ++axis)
      gradient[axis] = -gradient[axis];
    return -distance;
  }
  return distance;
}

// Box walls: the density and density gradient of the whole solid are computed
// exactly and handed to the solver as one equivalent contact, so a particle in
// a corner sees the same rest density as one in the interior.
inline void ProcessBoxParticle(const BenderBoundaryView &boundary,
                               const Real *xi, const Real *local,
                               Real *boundary_position, Real *boundary_volume,
                               Real *boundary_velocity,
                               Real *boundary_surface_distance,
                               Real *position_out, Real *velocity_out,
                               int64_t &active_boundary_count,
                               int64_t &tunneled_count) {
  const Real h = boundary.support_radius;
  Real grad_local[3];
  const Real dist = BoxSignedDistance(boundary, local, grad_local);
  if (dist >= h)
    return;
  // The integral stays valid a little way into the solid, where it pushes the
  // particle back through the pressure solve like anywhere else. Only a deep
  // escape, where the integral saturates and loses its direction, needs the
  // recovery push.
  if (dist <= Real{-0.5} * h) {
    RecoverTunneledParticle(boundary, xi, grad_local, dist, boundary_volume,
                            position_out, velocity_out, tunneled_count);
    return;
  }
  Real lambda = Real{0};
  Real gradient[3];
  boxWallIntegral(local, boundary.box_min, boundary.box_max,
                  boundary.map_thickness, boundary.solid_inside,
                  boundary.closed_faces, boundary.simulation_2d, h, lambda,
                  gradient);
  // Below this the wall changes the density by less than 0.001%.
  if (!(lambda > Real{1.0e-5}))
    return;
  Real direction[3] = {Real{0}, Real{0}, Real{0}};
  Real q = Real{0};
  const Real slope = std::sqrt(Dot3(gradient, gradient));
  if (slope * h > Real{1.0e-6} * lambda) {
    q = cubicDistanceForRatio(std::min(slope * h / lambda, Real{100}));
    RotateVectorToWorld(boundary, gradient, direction);
    for (int axis = 0; axis < 3; ++axis)
      direction[axis] /= slope;
  }
  const Real normalisation = boundary.simulation_2d
                                 ? Real{40} / (Real{7} * kPi) / (h * h)
                                 : Real{8} / kPi / (h * h * h);
  for (int axis = 0; axis < 3; ++axis)
    boundary_position[axis] = xi[axis] + q * h * direction[axis];
  BoundaryPointVelocity(boundary, boundary_position, boundary_velocity);
  if (boundary_surface_distance != nullptr)
    *boundary_surface_distance = dist;
  *boundary_volume = lambda / (normalisation * CubicKernelShape(q));
  active_boundary_count += 1;
}

// Boundary state of one active fluid particle against one body. The contact
// point and volume are overwritten only when the particle maps into the body's
// contact band or has tunneled.
inline void ProcessBoundaryParticle(const BenderBoundaryView &boundary,
                                    const Real *xi, Real *boundary_position,
                                    Real *boundary_volume,
                                    Real *boundary_velocity,
                                    Real *boundary_surface_distance,
                                    Real *position_out,
                                    Real *velocity_out,
                                    int64_t &active_boundary_count,
                                    int64_t &tunneled_count) {
  Real local[3];
  WorldToLocal(boundary, xi, local);
  int cell_id = -1;
  Real cell_xi[3] = {Real{0}, Real{0}, Real{0}};
  if (!CellCoordinates(boundary, local, cell_id, cell_xi))
    return;
  if (boundary.analytic_box) {
    ProcessBoxParticle(boundary, xi, local, boundary_position, boundary_volume,
                       boundary_velocity, boundary_surface_distance,
                       position_out, velocity_out, active_boundary_count,
                       tunneled_count);
    return;
  }
  // The volume map's signed-distance field already encodes solid_inside
  // (BoxVolumeMap negates raw phi at construction), so the sign must not be
  // flipped again here. A positive distance is the fluid side for both a
  // container (solid_inside=false) and a solid body (solid_inside=true).
  const Real dist = QueryFieldAtCell(boundary, boundary.signed_distance_nodes,
                                     cell_id, cell_xi);
  // The SDF gradient (the boundary normal) is only needed within the contact
  // band (dist < support_radius) and for tunneled particles (dist <= 0). It
  // costs 6x the 32-node interpolation, so skip it for the deep interior.
  Real grad_local[3] = {Real{0}, Real{0}, Real{0}};
  if (dist < boundary.support_radius) {
    QueryFieldGradientAtCell(boundary, boundary.signed_distance_nodes, cell_id,
                             cell_xi, grad_local);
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
      const Real d = std::max(dist + Real{0.5} * boundary.particle_radius,
                              Real{2} * boundary.particle_radius);
      boundary_position[0] = xi[0] - d * normal[0];
      boundary_position[1] = xi[1] - d * normal[1];
      boundary_position[2] = xi[2] - d * normal[2];
      BoundaryPointVelocity(boundary, boundary_position, boundary_velocity);
      // Distance from the particle to the surface. boundary_position is
      // deliberately pushed deeper than that (SPlisHSPlasH keeps it at least a
      // diameter away "to avoid strong pressure forces"), but Bender et al.
      // 2020 Eq. 14 and Fig. 5 define the closest surface point x* = xi -
      // dist*n, and that is where the viscous tangential samples belong.
      if (boundary_surface_distance != nullptr)
        *boundary_surface_distance = dist;
      *boundary_volume = volume;
      active_boundary_count += 1;
    }
  } else if (dist <= Real{0}) {
    RecoverTunneledParticle(boundary, xi, grad_local, dist, boundary_volume,
                            position_out, velocity_out, tunneled_count);
  }
  // The map includes eight support radii of padding; out-of-map particles have
  // no kernel interaction with this boundary in the current step.
}

// Writes the copy-through / zeroed defaults for one particle's boundary slot.
inline void DefaultBoundarySlot(const Real *xi, Real *boundary_position,
                                Real *boundary_volume,
                                Real *boundary_velocity,
                                Real *boundary_surface_distance) {
  *boundary_volume = Real{0};
  if (boundary_surface_distance != nullptr)
    *boundary_surface_distance = Real{0};
  boundary_position[0] = xi[0];
  boundary_position[1] = xi[1];
  boundary_position[2] = xi[2];
  boundary_velocity[0] = boundary_velocity[1] = boundary_velocity[2] = Real{0};
}

// Removes the velocity component that would take particle i closer than its
// radius to the wall with inward normal `normal_local`, `depth` away.
inline void LimitAlongNormal(const BenderBoundaryView &boundary,
                             const FluidModelView &fluid, int64_t body,
                             int64_t i, const Real *normal_local, Real depth,
                             Real time_step_size, int thread,
                             Real *velocity) {
  const Real *x = fluid.positions + 3 * i;
  Real normal[3];
  RotateVectorToWorld(boundary, normal_local, normal);
  Real wall_velocity[3];
  BoundaryPointVelocity(boundary, x, wall_velocity);
  Real approach = Real{0};
  for (int axis = 0; axis < 3; ++axis)
    approach += (velocity[axis] - wall_velocity[axis]) * normal[axis];
  const Real allowed =
      -std::max(depth - boundary.particle_radius, Real{0}) / time_step_size;
  if (!(approach < allowed))
    return;
  Real change[3];
  for (int axis = 0; axis < 3; ++axis) {
    change[axis] = (allowed - approach) * normal[axis];
    velocity[axis] += change[axis];
  }
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr ||
      fluid.body_position == nullptr || !fluid.body_dynamic[body])
    return;
  const Real impulse_rate = fluid.density0 * fluid.volumes[i] / time_step_size;
  const Real *center = fluid.body_position + 3 * body;
  Real force[3], arm[3];
  for (int axis = 0; axis < 3; ++axis) {
    force[axis] = -impulse_rate * change[axis];
    arm[axis] = x[axis] - depth * normal[axis] - center[axis];
  }
  const int64_t base = fluid.bodyForceBase(body, thread);
  for (int axis = 0; axis < 3; ++axis)
    fluid.body_force[base + axis] += force[axis];
  fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
  fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
  fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
}

inline void LimitParticleApproach(const BenderBoundaryView &boundary,
                                  const FluidModelView &fluid, int64_t body,
                                  int64_t i, Real time_step_size, int thread,
                                  Real *velocity) {
  if (!boundary.analytic_box)
    return;
  Real local[3];
  WorldToLocal(boundary, fluid.positions + 3 * i, local);
  if (boundary.solid_inside) {
    Real normal[3];
    const Real depth = BoxSignedDistance(boundary, local, normal);
    if (depth < boundary.support_radius)
      LimitAlongNormal(boundary, fluid, body, i, normal, depth,
                       time_step_size, thread, velocity);
    return;
  }
  // A container: every closed face on its own, so edges and corners are exact.
  for (int face = 0; face < 6; ++face) {
    if (boundary.closed_faces[face] != kFaceClosed)
      continue;
    const int axis = face / 2;
    Real normal[3] = {Real{0}, Real{0}, Real{0}};
    normal[axis] = face % 2 == 0 ? Real{1} : Real{-1};
    const Real plane =
        face % 2 == 0 ? boundary.box_min[axis] : boundary.box_max[axis];
    const Real depth =
        normal[axis] * (local[axis] - plane) - boundary.map_thickness;
    if (depth < boundary.support_radius)
      LimitAlongNormal(boundary, fluid, body, i, normal, depth,
                       time_step_size, thread, velocity);
  }
}

// Extracts body b's single-body view from a batched, offset-indexed batch view.
inline BenderBoundaryView ViewForBody(const BenderBoundaryBatchView &batch,
                                      int64_t b) {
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
  for (int f = 0; f < 6; ++f)
    v.closed_faces[f] = batch.closed_faces[6 * b + f];
  v.analytic_box = batch.contact_geometry_kinds != nullptr &&
                   batch.contact_geometry_kinds[b] != 1;
  v.simulation_2d = batch.simulation_2d;
  return v;
}

} // namespace

void computeBenderBoundaryStateBatched(
    const Real *positions, const Real *velocities, const bool *active,
    int64_t capacity, int64_t active_count,
    const BenderBoundaryBatchView &batch, Real *positions_out,
    Real *velocities_out, Real *boundary_positions, Real *boundary_volumes,
    Real *boundary_velocities, Real *boundary_surface_distances,
    Real *diagnostics) {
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
#pragma omp parallel for reduction(+ : active_boundary_count, tunneled_count)  \
    schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    // A fluid particle owns its output row. Boundary bodies are deliberately
    // visited in scene order, matching SPlisHSPlasH and making recovery from
    // overlapping solids deterministic without concurrent writes.
    for (int64_t b = 0; b < body_count; ++b) {
      const int64_t slot = b * capacity + i;
      const Real *xi = positions_out + 3 * i;
      Real *surface_distance = boundary_surface_distances == nullptr
                                   ? nullptr
                                   : boundary_surface_distances + slot;
      DefaultBoundarySlot(xi, boundary_positions + 3 * slot,
                          boundary_volumes + slot,
                          boundary_velocities + 3 * slot, surface_distance);
      if (!active[i])
        continue;
      const BenderBoundaryView view = ViewForBody(batch, b);
      ProcessBoundaryParticle(
          view, xi, boundary_positions + 3 * slot, boundary_volumes + slot,
          boundary_velocities + 3 * slot, surface_distance,
          positions_out + 3 * i, velocities_out + 3 * i, active_boundary_count,
          tunneled_count);
    }
  }
  // Inactive tail (i in [n, capacity)) for every body: zeroed boundary slot,
  // fluid state copied through once (b == 0 writes outputs).
  if (capacity > n) {
#pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < body_count * (capacity - n); ++row) {
      const int64_t span = capacity - n;
      const int64_t b = row / span;
      const int64_t i = n + (row - b * span);
      const int64_t slot = b * capacity + i;
      DefaultBoundarySlot(positions + 3 * i, boundary_positions + 3 * slot,
                          boundary_volumes + slot,
                          boundary_velocities + 3 * slot,
                          boundary_surface_distances == nullptr
                              ? nullptr
                              : boundary_surface_distances + slot);
      if (b == 0) {
        positions_out[3 * i + 0] = positions[3 * i + 0];
        positions_out[3 * i + 1] = positions[3 * i + 1];
        positions_out[3 * i + 2] = positions[3 * i + 2];
        velocities_out[3 * i + 0] = velocities[3 * i + 0];
        velocities_out[3 * i + 1] = velocities[3 * i + 1];
        velocities_out[3 * i + 2] = velocities[3 * i + 2];
      }
    }
  }
  diagnostics[21] = static_cast<Real>(omp_get_wtime() - t0);
  diagnostics[22] = static_cast<Real>(active_boundary_count);
  diagnostics[23] = static_cast<Real>(tunneled_count);
}

void computeBenderBoundaryStateBatchedReplay(
    Real *positions, Real *velocities, const bool *active, int64_t capacity,
    int64_t active_count, const BenderBoundaryBatchView &batch,
    Real *boundary_positions, Real *boundary_volumes,
    Real *boundary_velocities, Real *boundary_surface_distances,
    Real *diagnostics) {
  const int64_t particle_count = std::min(capacity, active_count);
  int64_t active_boundary_count = 0;
  int64_t tunneled_count = 0;
  for (int64_t particle = 0; particle < capacity; ++particle) {
    for (int64_t body = 0; body < batch.body_count; ++body) {
      const int64_t slot = body * capacity + particle;
      const Real *position = positions + 3 * particle;
      Real *surface_distance = boundary_surface_distances == nullptr
                                   ? nullptr
                                   : boundary_surface_distances + slot;
      DefaultBoundarySlot(position, boundary_positions + 3 * slot,
                          boundary_volumes + slot,
                          boundary_velocities + 3 * slot, surface_distance);
      if (particle < particle_count && active[particle]) {
        const BenderBoundaryView boundary = ViewForBody(batch, body);
        ProcessBoundaryParticle(
            boundary, position, boundary_positions + 3 * slot,
            boundary_volumes + slot, boundary_velocities + 3 * slot,
            surface_distance, positions + 3 * particle,
            velocities + 3 * particle, active_boundary_count, tunneled_count);
      }
    }
  }
  diagnostics[21] = Real{0};
  diagnostics[22] = static_cast<Real>(active_boundary_count);
  diagnostics[23] = static_cast<Real>(tunneled_count);
}

int containerWallFaces(const BenderBoundaryBatchView &batch, int64_t body,
                       const Real *x, const Real *gradient, WallFace *faces) {
  return containerWallFaces(ViewForBody(batch, body), body, x, gradient, faces);
}

int containerWallFaces(const BenderBoundaryView &boundary, int64_t body,
                       const Real *x, const Real *gradient, WallFace *faces) {
  if (!boundary.analytic_box || boundary.solid_inside)
    return 0;
  Real local[3];
  WorldToLocal(boundary, x, local);
  int count = 0;
  for (int axis = 0; axis < 3; ++axis) {
    // Body axes are the columns of the rotation.
    const Real *r = boundary.rigid_rotation;
    const Real direction[3] = {r[axis], r[3 + axis], r[6 + axis]};
    const Real slope = Dot3(gradient, direction);
    if (slope == Real{0})
      continue;
    const int face = 2 * axis + (slope > Real{0} ? 1 : 0);
    if (boundary.closed_faces[face] != kFaceClosed)
      continue;
    const Real inward = slope > Real{0} ? Real{-1} : Real{1};
    const Real plane =
        slope > Real{0} ? boundary.box_max[axis] : boundary.box_min[axis];
    const Real distance = std::max(
        inward * (local[axis] - plane) - boundary.map_thickness, Real{0});
    if (distance >= boundary.support_radius)
      continue;
    WallFace &result = faces[count++];
    for (int c = 0; c < 3; ++c)
      result.normal[c] = inward * direction[c];
    result.flux = std::fabs(slope);
    result.distance = distance;
    result.body = body;
  }
  return count;
}

void limitWallApproach(const BenderBoundaryBatchView &batch,
                       const FluidModelView &fluid, Real time_step_size,
                       Real *velocities, bool parallel) {
  if (!(time_step_size > Real{0}))
    return;
  if (parallel) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < fluid.active_count; ++i) {
      if (!fluid.active[i])
        continue;
      for (int64_t body = 0; body < batch.body_count; ++body)
        LimitParticleApproach(ViewForBody(batch, body), fluid, body, i,
                              time_step_size, omp_get_thread_num(),
                              velocities + 3 * i);
    }
    return;
  }
  for (int64_t i = 0; i < fluid.active_count; ++i) {
    if (!fluid.active[i])
      continue;
    for (int64_t body = 0; body < batch.body_count; ++body)
      LimitParticleApproach(ViewForBody(batch, body), fluid, body, i,
                            time_step_size, 0, velocities + 3 * i);
  }
}

} // namespace hagelslag
