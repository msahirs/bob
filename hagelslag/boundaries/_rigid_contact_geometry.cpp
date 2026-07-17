#include "hagelslag/boundaries/_rigid_contact_geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hagelslag {
namespace {

inline Real Norm3(const Real* value) {
  return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

inline void Normalize(Real* value) {
  const Real length = Norm3(value);
  if (length > Real{0}) {
    value[0] /= length;
    value[1] /= length;
    value[2] /= length;
  }
}

inline Real Dot3(const Real* first, const Real* second) {
  return first[0] * second[0] + first[1] * second[1] +
      first[2] * second[2];
}

inline void Cross3(const Real* first, const Real* second, Real* result) {
  result[0] = first[1] * second[2] - first[2] * second[1];
  result[1] = first[2] * second[0] - first[0] * second[2];
  result[2] = first[0] * second[1] - first[1] * second[0];
}

inline void LocalToWorld(const Real* local, const Real* position,
                         const Real* rotation, Real* world) {
  for (int row = 0; row < 3; ++row) {
    world[row] = position[row] + rotation[3 * row] * local[0] +
        rotation[3 * row + 1] * local[1] + rotation[3 * row + 2] * local[2];
  }
}

inline void WorldToLocal(const Real* world, const Real* position,
                         const Real* rotation, Real* local) {
  const Real relative[3] = {
      world[0] - position[0], world[1] - position[1],
      world[2] - position[2]};
  for (int axis = 0; axis < 3; ++axis) {
    local[axis] = rotation[axis] * relative[0] + rotation[3 + axis] * relative[1] +
        rotation[6 + axis] * relative[2];
  }
}

inline void RotationColumn(const Real* rotation, int column, Real* output) {
  output[0] = rotation[column];
  output[1] = rotation[3 + column];
  output[2] = rotation[6 + column];
}

// The support point is deliberately the midpoint of every supporting edge or
// face.  This is the unique point invariant under each symmetry that leaves
// the support feature unchanged, and avoids an arbitrary vertex choice at a
// face--face contact.
void BoxSupportPoint(const NativeContactGeometryView& geometry,
                     const Real* position, const Real* rotation,
                     const Real* direction, bool maximum, Real* result) {
  Real local[3];
  for (int axis = 0; axis < 3; ++axis) {
    Real world_axis[3];
    RotationColumn(rotation, axis, world_axis);
    const Real projection = Dot3(world_axis, direction);
    if (projection > Real{0}) {
      local[axis] = maximum ? geometry.local_max[axis] : geometry.local_min[axis];
    } else if (projection < Real{0}) {
      local[axis] = maximum ? geometry.local_min[axis] : geometry.local_max[axis];
    } else {
      local[axis] = Real{0.5} *
          (geometry.local_min[axis] + geometry.local_max[axis]);
    }
  }
  LocalToWorld(local, position, rotation, result);
}

bool QueryBoxPair(const NativeContactGeometryView& source,
                  const NativeContactGeometryView& target,
                  const Real* source_position, const Real* source_rotation,
                  const Real* target_position, const Real* target_rotation,
                  NativePairContact* result) {
  Real source_center_local[3], target_center_local[3];
  Real source_half[3], target_half[3];
  Real source_center[3], target_center[3];
  Real source_axes[3][3], target_axes[3][3];
  for (int axis = 0; axis < 3; ++axis) {
    source_center_local[axis] = Real{0.5} *
        (source.local_min[axis] + source.local_max[axis]);
    target_center_local[axis] = Real{0.5} *
        (target.local_min[axis] + target.local_max[axis]);
    source_half[axis] = Real{0.5} *
        (source.local_max[axis] - source.local_min[axis]);
    target_half[axis] = Real{0.5} *
        (target.local_max[axis] - target.local_min[axis]);
    RotationColumn(source_rotation, axis, source_axes[axis]);
    RotationColumn(target_rotation, axis, target_axes[axis]);
  }
  LocalToWorld(source_center_local, source_position, source_rotation, source_center);
  LocalToWorld(target_center_local, target_position, target_rotation, target_center);

  // A convex prism pair is separated exactly by a face normal or by the
  // normal of one edge from each prism.  Keeping the query here confines that
  // primitive-specific fact to the geometry provider; the contact generator
  // consumes only a signed gap, normal, and point.
  Real best_gap = -std::numeric_limits<Real>::infinity();
  Real best_normal[3] = {Real{1}, Real{0}, Real{0}};
  int best_source_face_axis = -1;
  int best_target_face_axis = -1;
  // Independent per-box face-axis maxima, tracked alongside the global SAT
  // winner.  Two parallel faces at equal separation are a single tied
  // separating axis; recording only the first side to reach `consider_axis`
  // would silently drop the other side's face identity and misclassify an
  // exact face--face contact as a single-point feature pair.
  Real source_face_gap = -std::numeric_limits<Real>::infinity();
  int source_face_best_axis = -1;
  Real target_face_gap = -std::numeric_limits<Real>::infinity();
  int target_face_best_axis = -1;
  const Real center_delta[3] = {
      source_center[0] - target_center[0], source_center[1] - target_center[1],
      source_center[2] - target_center[2]};
  auto consider_axis = [&](const Real* raw_axis, int source_face_axis,
                           int target_face_axis) {
    const Real length = Norm3(raw_axis);
    if (!(length > std::numeric_limits<Real>::epsilon())) return;
    Real normal[3] = {raw_axis[0] / length, raw_axis[1] / length,
                      raw_axis[2] / length};
    if (Dot3(center_delta, normal) < Real{0}) {
      normal[0] = -normal[0];
      normal[1] = -normal[1];
      normal[2] = -normal[2];
    }
    Real source_radius = Real{0};
    Real target_radius = Real{0};
    for (int axis = 0; axis < 3; ++axis) {
      source_radius += source_half[axis] * std::abs(Dot3(source_axes[axis], normal));
      target_radius += target_half[axis] * std::abs(Dot3(target_axes[axis], normal));
    }
    const Real gap = Dot3(center_delta, normal) - source_radius - target_radius;
    if (source_face_axis >= 0 && gap > source_face_gap) {
      source_face_gap = gap;
      source_face_best_axis = source_face_axis;
    }
    if (target_face_axis >= 0 && gap > target_face_gap) {
      target_face_gap = gap;
      target_face_best_axis = target_face_axis;
    }
    if (gap > best_gap) {
      best_gap = gap;
      std::copy(normal, normal + 3, best_normal);
      best_source_face_axis = source_face_axis;
      best_target_face_axis = target_face_axis;
    }
  };
  for (int axis = 0; axis < 3; ++axis) {
    consider_axis(source_axes[axis], axis, -1);
    consider_axis(target_axes[axis], -1, axis);
  }
  for (int source_axis = 0; source_axis < 3; ++source_axis) {
    for (int target_axis = 0; target_axis < 3; ++target_axis) {
      Real edge_normal[3];
      Cross3(source_axes[source_axis], target_axes[target_axis], edge_normal);
      consider_axis(edge_normal, -1, -1);
    }
  }
  // The winning axis may be a face axis from only one box even though the
  // other box's own best face axis is exactly parallel and ties the same
  // separation -- e.g. two axis-aligned boxes of equal size stacked
  // face-to-face.  Recover that tied face identity from the independent
  // per-box maxima so the coplanar branch below still fires.
  if (best_source_face_axis < 0 && source_face_best_axis >= 0 &&
      source_face_gap >= best_gap - std::numeric_limits<Real>::epsilon() *
              std::max(Real{1}, std::abs(best_gap)) &&
      std::abs(Dot3(source_axes[source_face_best_axis], best_normal)) >=
          std::nextafter(Real{1}, Real{0})) {
    best_source_face_axis = source_face_best_axis;
  }
  if (best_target_face_axis < 0 && target_face_best_axis >= 0 &&
      target_face_gap >= best_gap - std::numeric_limits<Real>::epsilon() *
              std::max(Real{1}, std::abs(best_gap)) &&
      std::abs(Dot3(target_axes[target_face_best_axis], best_normal)) >=
          std::nextafter(Real{1}, Real{0})) {
    best_target_face_axis = target_face_best_axis;
  }
  Real source_support[3], target_support[3];
  BoxSupportPoint(source, source_position, source_rotation, best_normal, false,
                  source_support);
  BoxSupportPoint(target, target_position, target_rotation, best_normal, true,
                  target_support);
  result->gap = best_gap;
  std::copy(best_normal, best_normal + 3, result->normal);
  result->point_count = 1;
  for (int axis = 0; axis < 3; ++axis) {
    result->points[0][axis] = Real{0.5} *
        (source_support[axis] + target_support[axis]);
  }
  // A face--face feature pair has four extremal contact wrenches.  The
  // analytic provider returns those vertices directly instead of expecting
  // the solver to infer them from quadrature samples.  Non-coplanar feature
  // pairs correctly remain a single point contact.
  const int source_face_axis = best_source_face_axis >= 0
      ? best_source_face_axis : best_target_face_axis;
  const bool source_face = best_source_face_axis >= 0;
  const int target_face_axis = best_target_face_axis >= 0
      ? best_target_face_axis : best_source_face_axis;
  const bool target_face = best_target_face_axis >= 0;
  const Real alignment = source_face && target_face
      ? std::abs(Dot3(source_axes[source_face_axis], target_axes[target_face_axis]))
      : Real{0};
  if (source_face && target_face && alignment >= std::nextafter(Real{1}, Real{0})) {
    const NativeContactGeometryView& face_geometry = source_face ? source : target;
    const Real* face_position = source_face ? source_position : target_position;
    const Real* face_rotation = source_face ? source_rotation : target_rotation;
    const int face_axis = source_face ? source_face_axis : target_face_axis;
    const Real face_projection = Dot3(
        source_face ? source_axes[face_axis] : target_axes[face_axis], best_normal);
    for (int corner = 0; corner < 4; ++corner) {
      Real local[3];
      int tangent = 0;
      for (int axis = 0; axis < 3; ++axis) {
        if (axis == face_axis) {
          const bool upper = source_face ? face_projection < Real{0}
                                         : face_projection > Real{0};
          local[axis] = upper ? face_geometry.local_max[axis]
                              : face_geometry.local_min[axis];
        } else {
          local[axis] = (corner & (1 << tangent))
              ? face_geometry.local_max[axis] : face_geometry.local_min[axis];
          ++tangent;
        }
      }
      Real face_point[3];
      LocalToWorld(local, face_position, face_rotation, face_point);
      for (int axis = 0; axis < 3; ++axis) {
        result->points[corner][axis] = Real{0.5} *
            (face_point[axis] + (source_face ? target_support[axis] : source_support[axis]));
      }
    }
    result->point_count = 4;
  }
  return true;
}

bool QueryBox(
    const NativeContactGeometryView& geometry, const Real* point,
    const Real* preferred_normal, Real normal_tolerance, Real* distance,
    Real* normal) {
  Real center[3], half[3], q[3], positive[3];
  bool outside = false;
  for (int axis = 0; axis < 3; ++axis) {
    center[axis] = Real{0.5} * (geometry.local_min[axis] + geometry.local_max[axis]);
    half[axis] = Real{0.5} * (geometry.local_max[axis] - geometry.local_min[axis]);
    q[axis] = std::abs(point[axis] - center[axis]) - half[axis];
    positive[axis] = std::max(q[axis], Real{0});
    // Within the contact tolerance the point lies in the boundary normal
    // cone.  Treating round-off-sized positive coordinates as an exterior
    // corner would manufacture a diagonal normal for an exact face contact.
    outside = outside || q[axis] > normal_tolerance;
  }
  if (outside) {
    *distance = Norm3(positive);
    for (int axis = 0; axis < 3; ++axis) {
      normal[axis] = positive[axis] * (point[axis] >= center[axis] ? Real{1} : Real{-1});
    }
    Normalize(normal);
    return true;
  }
  int nearest_axis = 0;
  for (int axis = 1; axis < 3; ++axis) {
    if (q[axis] > q[nearest_axis] + normal_tolerance) {
      nearest_axis = axis;
    } else if (std::abs(q[axis] - q[nearest_axis]) <= normal_tolerance &&
               preferred_normal != nullptr) {
      const Real candidate_sign =
          point[axis] >= center[axis] ? Real{1} : Real{-1};
      const Real current_sign = point[nearest_axis] >= center[nearest_axis]
          ? Real{1} : Real{-1};
      if (candidate_sign * preferred_normal[axis] >
          current_sign * preferred_normal[nearest_axis]) {
        nearest_axis = axis;
      }
    }
  }
  *distance = q[nearest_axis];
  normal[0] = normal[1] = normal[2] = Real{0};
  normal[nearest_axis] = point[nearest_axis] >= center[nearest_axis] ? Real{1} : Real{-1};
  return true;
}

bool QueryInteriorBox(
    const NativeContactGeometryView& geometry, const Real* point,
    Real* distance, Real* normal) {
  const Real face_distance[6] = {
      point[0] - geometry.local_min[0], geometry.local_max[0] - point[0],
      point[1] - geometry.local_min[1], geometry.local_max[1] - point[1],
      point[2] - geometry.local_min[2], geometry.local_max[2] - point[2]};
  const Real face_normal[6][3] = {
      {Real{1}, Real{0}, Real{0}}, {Real{-1}, Real{0}, Real{0}},
      {Real{0}, Real{1}, Real{0}}, {Real{0}, Real{-1}, Real{0}},
      {Real{0}, Real{0}, Real{1}}, {Real{0}, Real{0}, Real{-1}}};
  bool inside = true;
  int nearest = -1;
  Real nearest_distance = std::numeric_limits<Real>::max();
  Real penetration[3] = {Real{0}, Real{0}, Real{0}};
  for (int face = 0; face < 6; ++face) {
    if (geometry.closed_faces[face] == 0) continue;
    if (face_distance[face] < Real{0}) {
      inside = false;
      const Real depth = -face_distance[face];
      penetration[0] += depth * face_normal[face][0];
      penetration[1] += depth * face_normal[face][1];
      penetration[2] += depth * face_normal[face][2];
    }
    if (face_distance[face] < nearest_distance) {
      nearest_distance = face_distance[face];
      nearest = face;
    }
  }
  if (inside) {
    *distance = nearest_distance;
    for (int axis = 0; axis < 3; ++axis) normal[axis] = face_normal[nearest][axis];
  } else {
    *distance = -Norm3(penetration);
    for (int axis = 0; axis < 3; ++axis) normal[axis] = penetration[axis];
    Normalize(normal);
  }
  return nearest >= 0;
}

struct Dual3 {
  Real value;
  Real derivative[3];
};

Dual3 Constant(Real value) {
  return {value, {Real{0}, Real{0}, Real{0}}};
}

Dual3 Variable(Real value, int axis) {
  Dual3 result = Constant(value);
  result.derivative[axis] = Real{1};
  return result;
}

Dual3 operator+(const Dual3& a, const Dual3& b) {
  return {a.value + b.value,
          {a.derivative[0] + b.derivative[0],
           a.derivative[1] + b.derivative[1],
           a.derivative[2] + b.derivative[2]}};
}

Dual3 operator-(const Dual3& a, const Dual3& b) {
  return {a.value - b.value,
          {a.derivative[0] - b.derivative[0],
           a.derivative[1] - b.derivative[1],
           a.derivative[2] - b.derivative[2]}};
}

Dual3 operator*(const Dual3& a, const Dual3& b) {
  return {a.value * b.value,
          {a.derivative[0] * b.value + a.value * b.derivative[0],
           a.derivative[1] * b.value + a.value * b.derivative[1],
           a.derivative[2] * b.value + a.value * b.derivative[2]}};
}

Dual3 operator/(const Dual3& a, Real b) {
  return {a.value / b,
          {a.derivative[0] / b, a.derivative[1] / b, a.derivative[2] / b}};
}

Dual3 ShapeValue(int index, const Dual3& x, const Dual3& y, const Dual3& z) {
  const Dual3 one = Constant(Real{1});
  const Dual3 x2 = x * x, y2 = y * y, z2 = z * z;
  const Dual3 omx = one - x, opx = one + x;
  const Dual3 omy = one - y, opy = one + y;
  const Dual3 omz = one - z, opz = one + z;
  const Dual3 om3x = one - Constant(Real{3}) * x, op3x = one + Constant(Real{3}) * x;
  const Dual3 om3y = one - Constant(Real{3}) * y, op3y = one + Constant(Real{3}) * y;
  const Dual3 om3z = one - Constant(Real{3}) * z, op3z = one + Constant(Real{3}) * z;
  const Dual3 omx2 = one - x2, omy2 = one - y2, omz2 = one - z2;
  const Dual3 factor = (Constant(Real{9}) * (x2 + y2 + z2) - Constant(Real{19})) / Real{64};
  switch (index) {
    case 0: return factor * omx * omy * omz;
    case 1: return factor * opx * omy * omz;
    case 2: return factor * omx * opy * omz;
    case 3: return factor * opx * opy * omz;
    case 4: return factor * omx * omy * opz;
    case 5: return factor * opx * omy * opz;
    case 6: return factor * omx * opy * opz;
    case 7: return factor * opx * opy * opz;
    case 8: return Constant(Real{9}) * omx2 * om3x * omy * omz / Real{64};
    case 9: return Constant(Real{9}) * omx2 * op3x * omy * omz / Real{64};
    case 10: return Constant(Real{9}) * omx2 * om3x * omy * opz / Real{64};
    case 11: return Constant(Real{9}) * omx2 * op3x * omy * opz / Real{64};
    case 12: return Constant(Real{9}) * omx2 * om3x * opy * omz / Real{64};
    case 13: return Constant(Real{9}) * omx2 * op3x * opy * omz / Real{64};
    case 14: return Constant(Real{9}) * omx2 * om3x * opy * opz / Real{64};
    case 15: return Constant(Real{9}) * omx2 * op3x * opy * opz / Real{64};
    case 16: return Constant(Real{9}) * omy2 * om3y * omx * omz / Real{64};
    case 17: return Constant(Real{9}) * omy2 * op3y * omx * omz / Real{64};
    case 18: return Constant(Real{9}) * omy2 * om3y * opx * omz / Real{64};
    case 19: return Constant(Real{9}) * omy2 * op3y * opx * omz / Real{64};
    case 20: return Constant(Real{9}) * omy2 * om3y * omx * opz / Real{64};
    case 21: return Constant(Real{9}) * omy2 * op3y * omx * opz / Real{64};
    case 22: return Constant(Real{9}) * omy2 * om3y * opx * opz / Real{64};
    case 23: return Constant(Real{9}) * omy2 * op3y * opx * opz / Real{64};
    case 24: return Constant(Real{9}) * omz2 * om3z * omx * omy / Real{64};
    case 25: return Constant(Real{9}) * omz2 * op3z * omx * omy / Real{64};
    case 26: return Constant(Real{9}) * omz2 * om3z * omx * opy / Real{64};
    case 27: return Constant(Real{9}) * omz2 * op3z * omx * opy / Real{64};
    case 28: return Constant(Real{9}) * omz2 * om3z * opx * omy / Real{64};
    case 29: return Constant(Real{9}) * omz2 * op3z * opx * omy / Real{64};
    case 30: return Constant(Real{9}) * omz2 * om3z * opx * opy / Real{64};
    default: return Constant(Real{9}) * omz2 * op3z * opx * opy / Real{64};
  }
}

bool QueryCubicGrid(
    const NativeContactGeometryView& geometry, const Real* point,
    Real* distance, Real* normal) {
  int cell_index[3];
  Real xi_value[3];
  for (int axis = 0; axis < 3; ++axis) {
    if (point[axis] < geometry.map_domain_min[axis] ||
        point[axis] > geometry.map_domain_max[axis]) return false;
    cell_index[axis] = std::min(
        std::max(static_cast<int>(std::floor(
            (point[axis] - geometry.map_domain_min[axis]) *
            geometry.map_inv_cell_size[axis])), 0),
        geometry.map_resolution[axis] - 1);
    const Real sub_min = geometry.map_domain_min[axis] +
        static_cast<Real>(cell_index[axis]) * geometry.map_cell_size[axis];
    xi_value[axis] = Real{2} * (point[axis] - sub_min) /
        geometry.map_cell_size[axis] - Real{1};
  }
  const int cell_id = cell_index[0] + geometry.map_resolution[0] *
      (cell_index[1] + geometry.map_resolution[1] * cell_index[2]);
  const int32_t* cell = geometry.map_cells + 32 * cell_id;
  const Dual3 x = Variable(xi_value[0], 0);
  const Dual3 y = Variable(xi_value[1], 1);
  const Dual3 z = Variable(xi_value[2], 2);
  Dual3 field = Constant(Real{0});
  for (int node = 0; node < 32; ++node) {
    field = field + Constant(geometry.signed_distance_nodes[cell[node]]) *
        ShapeValue(node, x, y, z);
  }
  *distance = field.value;
  for (int axis = 0; axis < 3; ++axis) {
    normal[axis] = field.derivative[axis] * Real{2} /
        geometry.map_cell_size[axis];
  }
  Normalize(normal);
  return Norm3(normal) > Real{0};
}

}  // namespace

bool QuerySignedDistanceAndNormal(
    const NativeContactGeometryView& geometry, const Real* local_point,
    const Real* preferred_normal_local, Real normal_tolerance, Real* distance,
    Real* normal_local) {
  switch (geometry.kind) {
    case NativeContactGeometryKind::kBox:
      return QueryBox(
          geometry, local_point, preferred_normal_local, normal_tolerance,
          distance, normal_local);
    case NativeContactGeometryKind::kCubicSignedDistance:
      return QueryCubicGrid(geometry, local_point, distance, normal_local);
    case NativeContactGeometryKind::kInteriorBox:
      return QueryInteriorBox(geometry, local_point, distance, normal_local);
  }
  return false;
}

bool QueryPrimitivePair(
    const NativeContactGeometryView& source,
    const NativeContactGeometryView& target, const Real* source_position,
    const Real* source_rotation, const Real* target_position,
    const Real* target_rotation, NativePairContact* result) {
  if (source.kind == NativeContactGeometryKind::kBox &&
      target.kind == NativeContactGeometryKind::kBox) {
    return QueryBoxPair(
        source, target, source_position, source_rotation, target_position,
        target_rotation, result);
  }
  return false;
}

}  // namespace hagelslag
