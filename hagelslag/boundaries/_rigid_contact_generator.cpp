#include "hagelslag/boundaries/_rigid_contact_generator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include <omp.h>

#include "hagelslag/boundaries/_rigid_contact_geometry.h"
#include "hagelslag/boundaries/_rigid_contact_solver.h"

namespace hagelslag {
namespace {

struct SweptBounds {
  Real minimum[3];
  Real maximum[3];
};

struct BodyPair {
  int32_t first;
  int32_t second;
};

struct ContactRows {
  std::vector<Real> points;
  std::vector<Real> normals;
  std::vector<Real> gaps;
  std::vector<Real> weights;
  std::vector<Real> angular_a;
  std::vector<Real> angular_b;
  std::vector<int32_t> body_a;
  std::vector<int32_t> body_b;

  void Append(
      const Real* point, const Real* normal, const Real* angular_a_value,
      const Real* angular_b_value, Real gap, Real weight, int32_t a,
      int32_t b) {
    points.insert(points.end(), point, point + 3);
    normals.insert(normals.end(), normal, normal + 3);
    gaps.push_back(gap);
    weights.push_back(weight);
    angular_a.insert(
        angular_a.end(), angular_a_value, angular_a_value + 3);
    angular_b.insert(
        angular_b.end(), angular_b_value, angular_b_value + 3);
    body_a.push_back(a);
    body_b.push_back(b);
  }

  size_t Size() const { return gaps.size(); }

  // Reset length to zero while retaining the backing capacity, so the buffer
  // can be refilled on the next re-linearization pass without reallocating.
  void Clear() {
    points.clear();
    normals.clear();
    gaps.clear();
    weights.clear();
    angular_a.clear();
    angular_b.clear();
    body_a.clear();
    body_b.clear();
  }
};

inline void LocalToWorld(
    const Real* local, const Real* position, const Real* rotation,
    Real* world) {
  world[0] = rotation[0] * local[0] + rotation[1] * local[1] +
      rotation[2] * local[2] + position[0];
  world[1] = rotation[3] * local[0] + rotation[4] * local[1] +
      rotation[5] * local[2] + position[1];
  world[2] = rotation[6] * local[0] + rotation[7] * local[1] +
      rotation[8] * local[2] + position[2];
}

inline void WorldToLocal(
    const Real* world, const Real* position, const Real* rotation,
    Real* local) {
  const Real relative[3] = {
      world[0] - position[0], world[1] - position[1],
      world[2] - position[2]};
  local[0] = rotation[0] * relative[0] + rotation[3] * relative[1] +
      rotation[6] * relative[2];
  local[1] = rotation[1] * relative[0] + rotation[4] * relative[1] +
      rotation[7] * relative[2];
  local[2] = rotation[2] * relative[0] + rotation[5] * relative[1] +
      rotation[8] * relative[2];
}

inline void VectorToWorld(
    const Real* local, const Real* rotation, Real* world) {
  world[0] = rotation[0] * local[0] + rotation[1] * local[1] + rotation[2] * local[2];
  world[1] = rotation[3] * local[0] + rotation[4] * local[1] + rotation[5] * local[2];
  world[2] = rotation[6] * local[0] + rotation[7] * local[1] + rotation[8] * local[2];
}

inline void Cross3(const Real* a, const Real* b, Real* output) {
  output[0] = a[1] * b[2] - a[2] * b[1];
  output[1] = a[2] * b[0] - a[0] * b[2];
  output[2] = a[0] * b[1] - a[1] * b[0];
}

inline Real Dot3(const Real* a, const Real* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void DiscreteAngularCoefficient(
    const Real* local_point, const Real* current_rotation,
    const Real* predicted_rotation, const Real* angular_velocity, Real dt,
    const Real* normal_world, Real* coefficient) {
  Real radius_current[3];
  VectorToWorld(local_point, current_rotation, radius_current);
  // E = R_predicted R_current^T and n_pre = E^T n.
  Real normal_pre[3];
  for (int column = 0; column < 3; ++column) {
    normal_pre[column] = Real{0};
    for (int row = 0; row < 3; ++row) {
      Real e_row_column = Real{0};
      for (int inner = 0; inner < 3; ++inner) {
        e_row_column += predicted_rotation[3 * row + inner] *
            current_rotation[3 * column + inner];
      }
      normal_pre[column] += e_row_column * normal_world[row];
    }
  }
  Real base[3];
  Cross3(radius_current, normal_pre, base);

  const Real phi[3] = {
      dt * angular_velocity[0], dt * angular_velocity[1],
      dt * angular_velocity[2]};
  const Real theta_squared = Dot3(phi, phi);
  Real a, b;
  if (theta_squared > std::numeric_limits<Real>::epsilon()) {
    const Real theta = std::sqrt(theta_squared);
    a = (Real{1} - std::cos(theta)) / theta_squared;
    b = (theta - std::sin(theta)) / (theta_squared * theta);
  } else {
    // Analytic limits of the SO(3) right Jacobian coefficients.
    a = Real{0.5} - theta_squared / Real{24};
    b = Real{1} / Real{6} - theta_squared / Real{120};
  }
  Real phi_cross_base[3], phi_cross_twice[3];
  Cross3(phi, base, phi_cross_base);
  Cross3(phi, phi_cross_base, phi_cross_twice);
  // J_r(phi)^T = I + a[phi] + b[phi]^2.
  for (int axis = 0; axis < 3; ++axis) {
    coefficient[axis] = base[axis] + a * phi_cross_base[axis] +
        b * phi_cross_twice[axis];
  }
}

void PredictPose(
    const Real* position, const Real* rotation, const Real* velocity,
    const Real* angular_velocity, Real dt, Real* predicted_position,
    Real* predicted_rotation) {
  for (int axis = 0; axis < 3; ++axis) {
    predicted_position[axis] = position[axis] + dt * velocity[axis];
  }
  const Real speed = std::sqrt(Dot3(angular_velocity, angular_velocity));
  if (!(speed > Real{0})) {
    std::copy(rotation, rotation + 9, predicted_rotation);
    return;
  }
  const Real angle = dt * speed;
  const Real axis[3] = {
      angular_velocity[0] / speed, angular_velocity[1] / speed,
      angular_velocity[2] / speed};
  const Real sine = std::sin(angle);
  const Real cosine = std::cos(angle);
  const Real one_minus_cosine = Real{1} - cosine;
  const Real delta[9] = {
      cosine + axis[0] * axis[0] * one_minus_cosine,
      axis[0] * axis[1] * one_minus_cosine - axis[2] * sine,
      axis[0] * axis[2] * one_minus_cosine + axis[1] * sine,
      axis[1] * axis[0] * one_minus_cosine + axis[2] * sine,
      cosine + axis[1] * axis[1] * one_minus_cosine,
      axis[1] * axis[2] * one_minus_cosine - axis[0] * sine,
      axis[2] * axis[0] * one_minus_cosine - axis[1] * sine,
      axis[2] * axis[1] * one_minus_cosine + axis[0] * sine,
      cosine + axis[2] * axis[2] * one_minus_cosine};
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      predicted_rotation[3 * row + column] =
          delta[3 * row] * rotation[column] +
          delta[3 * row + 1] * rotation[3 + column] +
          delta[3 * row + 2] * rotation[6 + column];
    }
  }
}

NativeContactGeometryView GeometryView(
    int32_t body, const int32_t* geometry_kind,
    const Real* local_bounds_min, const Real* local_bounds_max,
    const int32_t* closed_faces, const Real* map_domain_min,
    const Real* map_domain_max, const int32_t* map_resolution,
    const Real* map_cell_size, const Real* map_inv_cell_size,
    const int32_t* map_cell_offsets, const int32_t* map_cells,
    const int32_t* signed_distance_node_offsets,
    const Real* signed_distance_nodes) {
  return {
      static_cast<NativeContactGeometryKind>(geometry_kind[body]),
      local_bounds_min + 3 * body,
      local_bounds_max + 3 * body,
      closed_faces + 6 * body,
      map_domain_min + 3 * body,
      map_domain_max + 3 * body,
      map_resolution + 3 * body,
      map_cell_size + 3 * body,
      map_inv_cell_size + 3 * body,
      map_cells + 32 * map_cell_offsets[body],
      signed_distance_nodes + signed_distance_node_offsets[body]};
}

Real QueryDirectedPair(
    int32_t source, int32_t target,
    const NativeContactGeometryView& target_geometry,
    const Real* contact_local_points, const Real* contact_weights,
    const int32_t* contact_point_offsets, const Real* position,
    const Real* rotation, const Real* current_position,
    const Real* current_rotation, bool initial_linearization,
    const Real* velocity,
    const Real* angular_velocity, Real dt, Real tolerance,
    ContactRows* output) {
  struct SampleQuery {
    Real point[3];
    Real normal[3];
    Real gap;
    Real predicted_gap;
    Real weight;
    Real angular_a[3];
    Real angular_b[3];
  };
  const Real* source_position = position + 3 * source;
  const Real* target_position = position + 3 * target;
  const Real* source_rotation = rotation + 9 * source;
  const Real* target_rotation = rotation + 9 * target;
  Real preferred_world[3] = {
      source_position[0] - target_position[0],
      source_position[1] - target_position[1],
      source_position[2] - target_position[2]};
  Real preferred_local[3];
  preferred_local[0] = target_rotation[0] * preferred_world[0] +
      target_rotation[3] * preferred_world[1] +
      target_rotation[6] * preferred_world[2];
  preferred_local[1] = target_rotation[1] * preferred_world[0] +
      target_rotation[4] * preferred_world[1] +
      target_rotation[7] * preferred_world[2];
  preferred_local[2] = target_rotation[2] * preferred_world[0] +
      target_rotation[5] * preferred_world[1] +
      target_rotation[8] * preferred_world[2];
  std::vector<SampleQuery> queries;
  queries.reserve(static_cast<size_t>(
      contact_point_offsets[source + 1] - contact_point_offsets[source]));
  Real minimum_predicted_gap = std::numeric_limits<Real>::max();
  for (int32_t sample = contact_point_offsets[source];
       sample < contact_point_offsets[source + 1]; ++sample) {
    const Real weight = contact_weights[sample];
    if (!(weight > Real{0})) continue;
    Real world_point[3], target_local[3], normal_local[3], normal_world[3];
    LocalToWorld(contact_local_points + 3 * sample, source_position,
                 source_rotation, world_point);
    WorldToLocal(world_point, target_position, target_rotation, target_local);
    Real predicted_gap = Real{0};
    if (!QuerySignedDistanceAndNormal(
            target_geometry, target_local, preferred_local, tolerance,
            &predicted_gap, normal_local)) continue;
    VectorToWorld(normal_local, target_rotation, normal_world);
    Real angular_a[3], angular_b[3];
    DiscreteAngularCoefficient(
        contact_local_points + 3 * sample, current_rotation + 9 * source,
        source_rotation, angular_velocity + 3 * source, dt, normal_world,
        angular_a);
    const Real target_surface_local[3] = {
        target_local[0] - predicted_gap * normal_local[0],
        target_local[1] - predicted_gap * normal_local[1],
        target_local[2] - predicted_gap * normal_local[2]};
    DiscreteAngularCoefficient(
        target_surface_local, current_rotation + 9 * target,
        target_rotation, angular_velocity + 3 * target, dt, normal_world,
        angular_b);
    const Real linear_velocity =
        Dot3(velocity + 3 * source, normal_world) +
        Dot3(angular_velocity + 3 * source, angular_a) -
        Dot3(velocity + 3 * target, normal_world) -
        Dot3(angular_velocity + 3 * target, angular_b);
    Real solver_gap = predicted_gap - dt * linear_velocity;
    Real solver_point[3] = {world_point[0], world_point[1], world_point[2]};
    Real solver_normal[3] = {normal_world[0], normal_world[1], normal_world[2]};
    if (initial_linearization) {
      LocalToWorld(
          contact_local_points + 3 * sample, current_position + 3 * source,
          current_rotation + 9 * source, solver_point);
      Real target_local_current[3], normal_local_current[3];
      WorldToLocal(
          solver_point, current_position + 3 * target,
          current_rotation + 9 * target, target_local_current);
      Real preferred_current_world[3] = {
          current_position[3 * source] - current_position[3 * target],
          current_position[3 * source + 1] - current_position[3 * target + 1],
          current_position[3 * source + 2] - current_position[3 * target + 2]};
      const Real* target_current_rotation = current_rotation + 9 * target;
      Real preferred_current_local[3] = {
          target_current_rotation[0] * preferred_current_world[0] +
              target_current_rotation[3] * preferred_current_world[1] +
              target_current_rotation[6] * preferred_current_world[2],
          target_current_rotation[1] * preferred_current_world[0] +
              target_current_rotation[4] * preferred_current_world[1] +
              target_current_rotation[7] * preferred_current_world[2],
          target_current_rotation[2] * preferred_current_world[0] +
              target_current_rotation[5] * preferred_current_world[1] +
              target_current_rotation[8] * preferred_current_world[2]};
      if (!QuerySignedDistanceAndNormal(
              target_geometry, target_local_current,
              preferred_current_local, tolerance, &solver_gap,
              normal_local_current)) continue;
      VectorToWorld(
          normal_local_current, target_current_rotation, solver_normal);
      Real source_radius[3] = {
          solver_point[0] - current_position[3 * source],
          solver_point[1] - current_position[3 * source + 1],
          solver_point[2] - current_position[3 * source + 2]};
      Real target_radius[3] = {
          solver_point[0] - solver_gap * solver_normal[0] -
              current_position[3 * target],
          solver_point[1] - solver_gap * solver_normal[1] -
              current_position[3 * target + 1],
          solver_point[2] - solver_gap * solver_normal[2] -
              current_position[3 * target + 2]};
      Cross3(source_radius, solver_normal, angular_a);
      Cross3(target_radius, solver_normal, angular_b);
    }
    SampleQuery query{{solver_point[0], solver_point[1], solver_point[2]},
                      {solver_normal[0], solver_normal[1], solver_normal[2]},
                      solver_gap, predicted_gap, weight,
                      {angular_a[0], angular_a[1], angular_a[2]},
                      {angular_b[0], angular_b[1], angular_b[2]}};
    minimum_predicted_gap = std::min(minimum_predicted_gap, query.predicted_gap);
    queries.push_back(query);
  }
  // Each iteration constrains the current closest contact manifold.  The
  // geometry is re-queried after every velocity update, so retaining rows from
  // a superseded closest feature would solve a different nonlinear problem.
  std::vector<size_t> support;
  for (const SampleQuery& query : queries) {
    const bool on_support = query.predicted_gap <= minimum_predicted_gap + tolerance &&
        query.predicted_gap <= tolerance;
    if (on_support) support.push_back(&query - queries.data());
  }
  if (support.empty()) return minimum_predicted_gap;

  // A coplanar frictionless patch has the same normal at every support point.
  // Its admissible resultant wrench cone is generated by the vertices of the
  // patch's tangent-plane convex hull; interior quadrature points add no
  // independent unilateral constraint.  Keeping only the hull is therefore an
  // exact manifold reduction for the sampled geometry, not a contact model
  // approximation.
  //
  // Each sample's normal is recovered independently through its own
  // WorldToLocal/SDF/VectorToWorld round trip, so two samples on the same
  // exact flat face are parallel only up to floating-point roundoff, not
  // bit-for-bit.  Requiring literal bitwise equality here makes the hull
  // reduction fire or not fire from run to run of the same physical
  // configuration, which changes the row set -- and therefore the LCP being
  // solved -- between otherwise-identical re-linearization passes.
  const SampleQuery& reference = queries[support.front()];
  const Real coplanar_tolerance = Real{64} * std::numeric_limits<Real>::epsilon();
  bool coplanar = true;
  for (size_t index : support) {
    if (Dot3(reference.normal, queries[index].normal) < Real{1} - coplanar_tolerance) {
      coplanar = false;
      break;
    }
  }
  if (!coplanar || support.size() <= 3) {
    for (size_t index : support) {
      const SampleQuery& query = queries[index];
      output->Append(
          query.point, query.normal, query.angular_a, query.angular_b,
          query.gap, query.weight, source, target);
    }
    return minimum_predicted_gap;
  }

  Real tangent_seed[3] = {Real{1}, Real{0}, Real{0}};
  if (std::abs(reference.normal[0]) > std::abs(reference.normal[1]) &&
      std::abs(reference.normal[0]) > std::abs(reference.normal[2])) {
    tangent_seed[0] = Real{0};
    tangent_seed[1] = Real{1};
  }
  Real tangent_u[3], tangent_v[3];
  Cross3(reference.normal, tangent_seed, tangent_u);
  const Real tangent_length = std::sqrt(Dot3(tangent_u, tangent_u));
  for (int axis = 0; axis < 3; ++axis) tangent_u[axis] /= tangent_length;
  Cross3(reference.normal, tangent_u, tangent_v);
  struct TangentPoint {
    Real u;
    Real v;
    size_t index;
  };
  std::vector<TangentPoint> projected;
  projected.reserve(support.size());
  for (size_t index : support) {
    projected.push_back({
        Dot3(queries[index].point, tangent_u),
        Dot3(queries[index].point, tangent_v), index});
  }
  std::sort(
      projected.begin(), projected.end(), [](const TangentPoint& first,
                                               const TangentPoint& second) {
        return first.u < second.u ||
            (first.u == second.u && first.v < second.v);
      });
  auto orientation = [](const TangentPoint& first, const TangentPoint& second,
                        const TangentPoint& third) {
    return (second.u - first.u) * (third.v - first.v) -
        (second.v - first.v) * (third.u - first.u);
  };
  std::vector<TangentPoint> hull;
  for (const TangentPoint& point : projected) {
    while (hull.size() >= 2 &&
           orientation(hull[hull.size() - 2], hull.back(), point) <= Real{0}) {
      hull.pop_back();
    }
    hull.push_back(point);
  }
  const size_t lower_size = hull.size();
  for (size_t reverse = projected.size(); reverse > 0; --reverse) {
    const TangentPoint& point = projected[reverse - 1];
    while (hull.size() > lower_size &&
           orientation(hull[hull.size() - 2], hull.back(), point) <= Real{0}) {
      hull.pop_back();
    }
    hull.push_back(point);
  }
  if (hull.size() > 1) hull.pop_back();
  for (const TangentPoint& point : hull) {
    const SampleQuery& query = queries[point.index];
    output->Append(
        query.point, query.normal, query.angular_a, query.angular_b,
        query.gap, query.weight, source, target);
  }
  return minimum_predicted_gap;
}

// This adapter is intentionally expressed only in terms of the provider
// contract.  No primitive identity or pair-specific algorithm leaks into the
// nonlinear generator.
bool QueryProviderPair(
    int32_t source, int32_t target,
    const NativeContactGeometryView& source_geometry,
    const NativeContactGeometryView& target_geometry,
    const Real* predicted_position, const Real* predicted_rotation,
    const Real* current_position, const Real* current_rotation,
    bool initial_linearization, const Real* velocity,
    const Real* angular_velocity, Real dt, Real tolerance, ContactRows* output,
    Real* predicted_gap) {
  NativePairContact predicted_contact;
  if (!QueryPrimitivePair(
          source_geometry, target_geometry, predicted_position + 3 * source,
          predicted_rotation + 9 * source, predicted_position + 3 * target,
          predicted_rotation + 9 * target, &predicted_contact)) {
    return false;
  }
  *predicted_gap = predicted_contact.gap;
  if (predicted_contact.gap > tolerance) return true;

  NativePairContact row_contact = predicted_contact;
  if (initial_linearization) {
    // The first Newton system is tangent to the known configuration.
    QueryPrimitivePair(
        source_geometry, target_geometry, current_position + 3 * source,
        current_rotation + 9 * source, current_position + 3 * target,
        current_rotation + 9 * target, &row_contact);
  }
  for (int point_index = 0; point_index < row_contact.point_count; ++point_index) {
    const Real* point = row_contact.points[point_index];
    Real source_local[3], target_local[3];
    WorldToLocal(
        point,
        initial_linearization ? current_position + 3 * source
                              : predicted_position + 3 * source,
        initial_linearization ? current_rotation + 9 * source
                              : predicted_rotation + 9 * source,
        source_local);
    WorldToLocal(
        point,
        initial_linearization ? current_position + 3 * target
                              : predicted_position + 3 * target,
        initial_linearization ? current_rotation + 9 * target
                              : predicted_rotation + 9 * target,
        target_local);
    Real angular_a[3], angular_b[3];
    if (initial_linearization) {
      Real source_radius[3] = {
          point[0] - current_position[3 * source],
          point[1] - current_position[3 * source + 1],
          point[2] - current_position[3 * source + 2]};
      Real target_radius[3] = {
          point[0] - current_position[3 * target],
          point[1] - current_position[3 * target + 1],
          point[2] - current_position[3 * target + 2]};
      Cross3(source_radius, row_contact.normal, angular_a);
      Cross3(target_radius, row_contact.normal, angular_b);
    } else {
      DiscreteAngularCoefficient(
          source_local, current_rotation + 9 * source,
          predicted_rotation + 9 * source, angular_velocity + 3 * source, dt,
          row_contact.normal, angular_a);
      DiscreteAngularCoefficient(
          target_local, current_rotation + 9 * target,
          predicted_rotation + 9 * target, angular_velocity + 3 * target, dt,
          row_contact.normal, angular_b);
    }
    const Real normal_velocity =
        Dot3(velocity + 3 * source, row_contact.normal) +
        Dot3(angular_velocity + 3 * source, angular_a) -
        Dot3(velocity + 3 * target, row_contact.normal) -
        Dot3(angular_velocity + 3 * target, angular_b);
    const Real row_gap = initial_linearization ? row_contact.gap :
        predicted_contact.gap - dt * normal_velocity;
    output->Append(
        point, row_contact.normal, angular_a, angular_b, row_gap,
        Real{1}, source, target);
  }
  return true;
}

}  // namespace

int SolveNativeRigidContacts(
    const int32_t* geometry_kind, const Real* local_bounds_min,
    const Real* local_bounds_max, const int32_t* closed_faces,
    const Real* contact_local_points, const Real* contact_weights,
    const int32_t* contact_point_offsets,
    const Real* pair_contact_local_points,
    const Real* pair_contact_weights,
    const int32_t* pair_contact_point_offsets,
    const Real* map_domain_min,
    const Real* map_domain_max, const int32_t* map_resolution,
    const Real* map_cell_size, const Real* map_inv_cell_size,
    const int32_t* map_cell_offsets, const int32_t* map_cells,
    const int32_t* signed_distance_node_offsets,
    const Real* signed_distance_nodes, int64_t body_count,
    const Real* position, const Real* rotation, const Real* inverse_mass,
    const Real* world_inertia_inverse, Real* velocity,
    Real* angular_velocity, Real dt, Real tolerance, int max_iterations,
    Real* diagnostics) {
  std::vector<SweptBounds> bounds(static_cast<size_t>(body_count));
  #pragma omp parallel for schedule(static)
  for (int64_t body = 0; body < body_count; ++body) {
    const Real* minimum = local_bounds_min + 3 * body;
    const Real* maximum = local_bounds_max + 3 * body;
    const Real center_local[3] = {
        Real{0.5} * (minimum[0] + maximum[0]),
        Real{0.5} * (minimum[1] + maximum[1]),
        Real{0.5} * (minimum[2] + maximum[2])};
    const Real half_local[3] = {
        Real{0.5} * (maximum[0] - minimum[0]),
        Real{0.5} * (maximum[1] - minimum[1]),
        Real{0.5} * (maximum[2] - minimum[2])};
    Real center_world[3];
    LocalToWorld(center_local, position + 3 * body, rotation + 9 * body,
                 center_world);
    const Real* body_rotation = rotation + 9 * body;
    const Real radius = std::sqrt(Dot3(half_local, half_local));
    const Real angular_speed = std::sqrt(
        Dot3(angular_velocity + 3 * body, angular_velocity + 3 * body));
    for (int axis = 0; axis < 3; ++axis) {
      const Real half_world =
          std::abs(body_rotation[3 * axis]) * half_local[0] +
          std::abs(body_rotation[3 * axis + 1]) * half_local[1] +
          std::abs(body_rotation[3 * axis + 2]) * half_local[2];
      const Real travel = dt *
          (std::abs(velocity[3 * body + axis]) + radius * angular_speed);
      bounds[static_cast<size_t>(body)].minimum[axis] =
          center_world[axis] - half_world - travel - tolerance;
      bounds[static_cast<size_t>(body)].maximum[axis] =
          center_world[axis] + half_world + travel + tolerance;
    }
  }

  std::vector<int32_t> order(static_cast<size_t>(body_count));
  std::iota(order.begin(), order.end(), int32_t{0});
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return bounds[static_cast<size_t>(a)].minimum[0] <
        bounds[static_cast<size_t>(b)].minimum[0];
  });
  std::vector<BodyPair> candidates;
  for (size_t first_slot = 0; first_slot < order.size(); ++first_slot) {
    const int32_t first = order[first_slot];
    for (size_t second_slot = first_slot + 1; second_slot < order.size(); ++second_slot) {
      const int32_t second = order[second_slot];
      if (bounds[static_cast<size_t>(second)].minimum[0] >
          bounds[static_cast<size_t>(first)].maximum[0]) break;
      if (!(inverse_mass[first] > Real{0}) && !(inverse_mass[second] > Real{0})) continue;
      bool overlaps = true;
      for (int axis = 1; axis < 3; ++axis) {
        overlaps = overlaps &&
            bounds[static_cast<size_t>(first)].minimum[axis] <=
                bounds[static_cast<size_t>(second)].maximum[axis] &&
            bounds[static_cast<size_t>(second)].minimum[axis] <=
                bounds[static_cast<size_t>(first)].maximum[axis];
      }
      if (overlaps) candidates.push_back({first, second});
    }
  }

  const int thread_count = std::max(1, omp_get_max_threads());
  if (diagnostics != nullptr) {
    diagnostics[24] = static_cast<Real>(candidates.size());
  }
  const std::vector<Real> free_velocity(velocity, velocity + 3 * body_count);
  const std::vector<Real> free_angular_velocity(
      angular_velocity, angular_velocity + 3 * body_count);
  int last_iterations = 0;
  int nonlinear_solves = 0;
  // The re-linearization map is not guaranteed to be contractive: a resting
  // multi-body configuration can settle into a limit cycle where the active
  // contact manifold itself flips between two nearby row sets every pass
  // (each individually solved to machine precision) without the deepest
  // predicted penetration ever shrinking below `tolerance`.  Always
  // returning whichever pass happens to run last -- an arbitrary phase of
  // that cycle -- lets the exhausted loop hand back a worse velocity than
  // one it already found.  Track the best (least penetrating) iterate seen
  // and fall back to it if the loop exhausts `max_iterations` without a
  // clean exit.
  Real best_minimum_predicted_gap = -std::numeric_limits<Real>::infinity();
  std::vector<Real> best_velocity(velocity, velocity + 3 * body_count);
  std::vector<Real> best_angular_velocity(
      angular_velocity, angular_velocity + 3 * body_count);
  int best_iterations = 0;
  // Buffers reused across re-linearization passes; their capacity persists so
  // only the first pass pays the allocation.
  std::vector<Real> predicted_position(static_cast<size_t>(3 * body_count));
  std::vector<Real> predicted_rotation(static_cast<size_t>(9 * body_count));
  std::vector<ContactRows> thread_rows(static_cast<size_t>(thread_count));
  std::vector<Real> thread_minimum(static_cast<size_t>(thread_count));
  ContactRows contacts;
  while (nonlinear_solves < max_iterations) {
    #pragma omp parallel for schedule(static)
    for (int64_t body = 0; body < body_count; ++body) {
      const Real body_dt = inverse_mass[body] > Real{0} ? dt : Real{0};
      PredictPose(
          position + 3 * body, rotation + 9 * body, velocity + 3 * body,
          angular_velocity + 3 * body, body_dt,
          predicted_position.data() + 3 * body,
          predicted_rotation.data() + 9 * body);
    }
    for (ContactRows& rows : thread_rows) rows.Clear();
    std::fill(
        thread_minimum.begin(), thread_minimum.end(),
        std::numeric_limits<Real>::max());
    #pragma omp parallel for schedule(dynamic)
    for (int64_t candidate = 0;
         candidate < static_cast<int64_t>(candidates.size()); ++candidate) {
      const int thread = omp_get_thread_num();
      ContactRows& rows = thread_rows[static_cast<size_t>(thread)];
      const int32_t first = candidates[static_cast<size_t>(candidate)].first;
      const int32_t second = candidates[static_cast<size_t>(candidate)].second;
      const NativeContactGeometryView first_geometry = GeometryView(
          first, geometry_kind, local_bounds_min, local_bounds_max, closed_faces,
          map_domain_min, map_domain_max, map_resolution, map_cell_size,
          map_inv_cell_size, map_cell_offsets, map_cells,
          signed_distance_node_offsets, signed_distance_nodes);
      const NativeContactGeometryView second_geometry = GeometryView(
          second, geometry_kind, local_bounds_min, local_bounds_max, closed_faces,
          map_domain_min, map_domain_max, map_resolution, map_cell_size,
          map_inv_cell_size, map_cell_offsets, map_cells,
          signed_distance_node_offsets, signed_distance_nodes);
      Real provider_gap = std::numeric_limits<Real>::max();
      const bool provider_handled = QueryProviderPair(
          first, second, first_geometry, second_geometry,
          predicted_position.data(), predicted_rotation.data(), position,
          rotation, nonlinear_solves == 0, velocity, angular_velocity, dt,
          tolerance, &rows, &provider_gap);
      if (provider_handled) {
        thread_minimum[static_cast<size_t>(thread)] = std::min(
            thread_minimum[static_cast<size_t>(thread)], provider_gap);
      }
      if (!provider_handled && inverse_mass[first] > Real{0}) {
        const bool static_target = !(inverse_mass[second] > Real{0});
        const Real directed_gap = QueryDirectedPair(
            first, second, second_geometry,
            static_target ? contact_local_points : pair_contact_local_points,
            static_target ? contact_weights : pair_contact_weights,
            static_target ? contact_point_offsets : pair_contact_point_offsets,
            predicted_position.data(), predicted_rotation.data(), position,
            rotation, nonlinear_solves == 0, velocity,
            angular_velocity, dt, tolerance, &rows);
        thread_minimum[static_cast<size_t>(thread)] = std::min(
            thread_minimum[static_cast<size_t>(thread)], directed_gap);
      }
      if (!provider_handled && inverse_mass[second] > Real{0}) {
        const bool static_target = !(inverse_mass[first] > Real{0});
        const Real directed_gap = QueryDirectedPair(
            second, first, first_geometry,
            static_target ? contact_local_points : pair_contact_local_points,
            static_target ? contact_weights : pair_contact_weights,
            static_target ? contact_point_offsets : pair_contact_point_offsets,
            predicted_position.data(), predicted_rotation.data(), position,
            rotation, nonlinear_solves == 0, velocity,
            angular_velocity, dt, tolerance, &rows);
        thread_minimum[static_cast<size_t>(thread)] = std::min(
            thread_minimum[static_cast<size_t>(thread)], directed_gap);
      }
    }

    Real minimum_predicted_gap = std::numeric_limits<Real>::max();
    contacts.Clear();
    size_t contact_count = 0;
    for (int thread = 0; thread < thread_count; ++thread) {
      contact_count += thread_rows[static_cast<size_t>(thread)].Size();
      minimum_predicted_gap = std::min(
          minimum_predicted_gap, thread_minimum[static_cast<size_t>(thread)]);
    }
    // `minimum_predicted_gap` measures the pose that the velocity already in
    // `velocity`/`angular_velocity` (this pass's incoming iterate, produced
    // by the previous solve) would reach.  Record it as the best iterate
    // before that state is overwritten below, so an exhausted, cycling loop
    // can fall back to the least-penetrating pose it actually found instead
    // of whichever pass happened to run last.
    if (contact_count == 0 || minimum_predicted_gap > best_minimum_predicted_gap) {
      best_minimum_predicted_gap = contact_count == 0
          ? std::numeric_limits<Real>::infinity() : minimum_predicted_gap;
      std::copy(velocity, velocity + 3 * body_count, best_velocity.begin());
      std::copy(
          angular_velocity, angular_velocity + 3 * body_count,
          best_angular_velocity.begin());
      best_iterations = last_iterations;
    }
    if (contact_count == 0 || minimum_predicted_gap >= -tolerance) {
      if (diagnostics != nullptr) {
        diagnostics[23] = static_cast<Real>(nonlinear_solves);
      }
      return last_iterations;
    }
    contacts.points.reserve(3 * contact_count);
    contacts.normals.reserve(3 * contact_count);
    contacts.gaps.reserve(contact_count);
    contacts.weights.reserve(contact_count);
    contacts.angular_a.reserve(3 * contact_count);
    contacts.angular_b.reserve(3 * contact_count);
    contacts.body_a.reserve(contact_count);
    contacts.body_b.reserve(contact_count);
    for (ContactRows& rows : thread_rows) {
      contacts.points.insert(contacts.points.end(), rows.points.begin(), rows.points.end());
      contacts.normals.insert(contacts.normals.end(), rows.normals.begin(), rows.normals.end());
      contacts.gaps.insert(contacts.gaps.end(), rows.gaps.begin(), rows.gaps.end());
      contacts.weights.insert(contacts.weights.end(), rows.weights.begin(), rows.weights.end());
      contacts.angular_a.insert(
          contacts.angular_a.end(), rows.angular_a.begin(), rows.angular_a.end());
      contacts.angular_b.insert(
          contacts.angular_b.end(), rows.angular_b.begin(), rows.angular_b.end());
      contacts.body_a.insert(contacts.body_a.end(), rows.body_a.begin(), rows.body_a.end());
      contacts.body_b.insert(contacts.body_b.end(), rows.body_b.begin(), rows.body_b.end());
    }
    // Newton linearizes g(q_n + dt v) about the current iterate, but every
    // linear complementarity problem solves for the total impulse from the
    // same unconstrained velocity.  Resetting here permits multipliers from a
    // previous linearization to decrease as well as increase.
    std::copy(free_velocity.begin(), free_velocity.end(), velocity);
    std::copy(
        free_angular_velocity.begin(), free_angular_velocity.end(),
        angular_velocity);
    last_iterations = SolveRigidContactsBatched(
        contacts.points.data(), contacts.normals.data(), contacts.gaps.data(),
        contacts.weights.data(), contacts.angular_a.data(),
        contacts.angular_b.data(), contacts.body_a.data(), contacts.body_b.data(),
        static_cast<int64_t>(contact_count), body_count,
        predicted_position.data(), predicted_rotation.data(),
        inverse_mass, world_inertia_inverse, velocity, angular_velocity, dt,
        tolerance, max_iterations, diagnostics);
    ++nonlinear_solves;
  }
  // Exhausted without a clean exit: hand back the least-penetrating iterate
  // ever found rather than the last pass run, which is an arbitrary phase of
  // whatever cycle the re-linearization settled into.
  std::copy(best_velocity.begin(), best_velocity.end(), velocity);
  std::copy(
      best_angular_velocity.begin(), best_angular_velocity.end(),
      angular_velocity);
  if (diagnostics != nullptr) {
    diagnostics[23] = static_cast<Real>(max_iterations);
  }
  return best_iterations;
}

}  // namespace hagelslag
