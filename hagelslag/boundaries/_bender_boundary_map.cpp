#include "hagelslag/boundaries/_bender_boundary_map.h"

#include "hagelslag/boundaries/_box_wall_integral.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {
namespace {

inline Real signedDistance(const Real *point,
                           const std::array<Real, 3> &box_min,
                           const std::array<Real, 3> &box_max, Real thickness,
                           bool solid_inside, bool closed_box,
                           const std::array<std::int32_t, 6> &closed_faces) {
  Real distance;
  if (closed_box) {
    Real positive_squared = Real{0};
    Real maximum_q = -std::numeric_limits<Real>::infinity();
    for (int axis = 0; axis < 3; ++axis) {
      const Real center = Real{0.5} * (box_min[axis] + box_max[axis]);
      const Real half_extent = Real{0.5} * (box_max[axis] - box_min[axis]);
      const Real q = std::abs(point[axis] - center) - half_extent;
      positive_squared += std::max(q, Real{0}) * std::max(q, Real{0});
      maximum_q = std::max(maximum_q, q);
    }
    const Real outside = std::sqrt(positive_squared);
    const Real inside = -std::min(maximum_q, Real{0});
    distance = inside - outside - thickness;
  } else {
    const Real face_distance[6] = {
        point[0] - box_min[0], box_max[0] - point[0], point[1] - box_min[1],
        box_max[1] - point[1], point[2] - box_min[2], box_max[2] - point[2]};
    bool inside = true;
    Real nearest = std::numeric_limits<Real>::infinity();
    Real penetration_squared = Real{0};
    for (int face = 0; face < 6; ++face) {
      if (closed_faces[face] != kFaceClosed)
        continue;
      inside = inside && face_distance[face] >= Real{0};
      nearest = std::min(nearest, face_distance[face]);
      const Real penetration = std::max(-face_distance[face], Real{0});
      penetration_squared += penetration * penetration;
    }
    distance = (inside ? nearest : -std::sqrt(penetration_squared)) - thickness;
  }
  return solid_inside ? -distance : distance;
}

Real cubicExtension(Real distance, Real support_radius, bool simulation_2d,
                    KernelMethod kernel_method) {
  if (distance <= Real{0})
    return Real{1};
  if (distance >= support_radius)
    return Real{0};
  const Real q = distance / support_radius;
  if (kernel_method == KernelMethod::PrecomputedCubic) {
    const unsigned int index = CubicKernelTableIndex(q);
    const auto &table = simulation_2d ? kCubic2DWTable : kCubicWTable;
    const Real normalization =
        simulation_2d ? Real{40} / (Real{7} * kPi) : Real{8} / kPi;
    return Real{0.5} * (table[index] + table[index + 1]) / normalization;
  }
  if (q <= Real{0.5}) {
    return Real{6} * q * q * q - Real{6} * q * q + Real{1};
  }
  const Real remainder = Real{1} - q;
  return Real{2} * remainder * remainder * remainder;
}

void gaussLegendre(int order, std::vector<Real> &nodes,
                   std::vector<Real> &weights) {
  nodes.resize(order);
  weights.resize(order);
  const Real tolerance =
      sizeof(Real) == sizeof(float) ? Real{1.0e-7} : Real{1.0e-14};
  for (int root = 0; root < order / 2; ++root) {
    Real x = std::cos(Real{3.14159265358979323846} *
                      (static_cast<Real>(root) + Real{0.75}) /
                      (static_cast<Real>(order) + Real{0.5}));
    Real previous;
    Real derivative = Real{0};
    do {
      previous = x;
      Real p0 = Real{1};
      Real p1 = x;
      for (int degree = 2; degree <= order; ++degree) {
        const Real p2 =
            ((Real{2} * degree - Real{1}) * x * p1 - (degree - Real{1}) * p0) /
            degree;
        p0 = p1;
        p1 = p2;
      }
      derivative = order * (x * p1 - p0) / (x * x - Real{1});
      x -= p1 / derivative;
    } while (std::abs(x - previous) > tolerance);
    const Real weight = Real{2} / ((Real{1} - x * x) * derivative * derivative);
    nodes[root] = -x;
    nodes[order - root - 1] = x;
    weights[root] = weight;
    weights[order - root - 1] = weight;
  }
}

void integrationRule(Real support_radius, bool simulation_2d,
                     std::vector<std::array<Real, 3>> &offsets,
                     std::vector<Real> &weights) {
  if (simulation_2d) {
    constexpr int sample_count = 30;
    const Real step = Real{2} * support_radius / sample_count;
    for (int x = 0; x < sample_count; ++x) {
      for (int y = 0; y < sample_count; ++y) {
        const Real px = -support_radius + (x + Real{0.5}) * step;
        const Real py = -support_radius + (y + Real{0.5}) * step;
        if (px * px + py * py < support_radius * support_radius) {
          offsets.push_back({px, py, Real{0}});
          weights.push_back(step * step);
        }
      }
    }
    return;
  }
  std::vector<Real> nodes;
  std::vector<Real> line_weights;
  gaussLegendre(30, nodes, line_weights);
  for (int x = 0; x < 30; ++x) {
    for (int y = 0; y < 30; ++y) {
      for (int z = 0; z < 30; ++z) {
        const std::array<Real, 3> point = {support_radius * nodes[x],
                                           support_radius * nodes[y],
                                           support_radius * nodes[z]};
        const Real squared_distance =
            point[0] * point[0] + point[1] * point[1] + point[2] * point[2];
        if (squared_distance <= support_radius * support_radius) {
          offsets.push_back(point);
          weights.push_back(support_radius * support_radius * support_radius *
                            line_weights[x] * line_weights[y] *
                            line_weights[z]);
        }
      }
    }
  }
}

} // namespace

BenderBoundaryMap
createBoxBoundaryMap(const std::array<Real, 3> &box_min,
                     const std::array<Real, 3> &box_max, Real support_radius,
                     Real particle_radius,
                     const std::array<std::int32_t, 3> &resolution,
                     bool simulation_2d, Real thickness, bool solid_inside,
                     const std::array<std::int32_t, 6> &closed_faces,
                     KernelMethod kernel_method) {
  BenderBoundaryMap result;
  std::array<std::int32_t, 6> active_faces = closed_faces;
  if (simulation_2d) {
    active_faces[4] = 0;
    active_faces[5] = 0;
  }
  result.box_min = box_min;
  result.box_max = box_max;
  result.resolution = resolution;
  result.support_radius = support_radius;
  result.particle_radius = particle_radius;
  result.thickness = thickness;
  result.solid_inside = solid_inside;
  result.closed_faces = active_faces;
  result.contact_geometry_kind = solid_inside ? 0 : 2;
  std::vector<Real> contact_nodes;
  std::vector<Real> contact_line_weights;
  gaussLegendre(8, contact_nodes, contact_line_weights);
  for (int axis = 0; axis < 3; ++axis) {
    const int first_tangent = (axis + 1) % 3;
    const int second_tangent = (axis + 2) % 3;
    const Real face_area = (box_max[first_tangent] - box_min[first_tangent]) *
                           (box_max[second_tangent] - box_min[second_tangent]);
    for (int side = 0; side < 2; ++side) {
      if (active_faces[2 * axis + side] != kFaceClosed)
        continue;
      for (int first = 0; first < 8; ++first) {
        for (int second = 0; second < 8; ++second) {
          Real point[3] = {Real{0.5} * (box_min[0] + box_max[0]),
                           Real{0.5} * (box_min[1] + box_max[1]),
                           Real{0.5} * (box_min[2] + box_max[2])};
          point[axis] = side == 0 ? box_min[axis] : box_max[axis];
          point[first_tangent] =
              Real{0.5} *
              ((Real{1} - contact_nodes[first]) * box_min[first_tangent] +
               (Real{1} + contact_nodes[first]) * box_max[first_tangent]);
          point[second_tangent] =
              Real{0.5} *
              ((Real{1} - contact_nodes[second]) * box_min[second_tangent] +
               (Real{1} + contact_nodes[second]) * box_max[second_tangent]);
          result.contact_local_points.insert(result.contact_local_points.end(),
                                             point, point + 3);
          result.contact_weights.push_back(Real{0.25} * face_area *
                                           contact_line_weights[first] *
                                           contact_line_weights[second]);
        }
      }
    }
  }
  for (int x = 0; x < 2; ++x) {
    for (int y = 0; y < 2; ++y) {
      for (int z = 0; z < 2; ++z) {
        const Real corner[3] = {x == 0 ? box_min[0] : box_max[0],
                                y == 0 ? box_min[1] : box_max[1],
                                z == 0 ? box_min[2] : box_max[2]};
        result.contact_local_points.insert(result.contact_local_points.end(),
                                           corner, corner + 3);
        result.contact_weights.push_back(Real{1});
        result.pair_contact_local_points.insert(
            result.pair_contact_local_points.end(), corner, corner + 3);
        result.pair_contact_weights.push_back(Real{1});
      }
    }
  }
  const Real padding = Real{8} * support_radius + thickness;
  const bool closed_box =
      !simulation_2d &&
      std::all_of(active_faces.begin(), active_faces.end(),
                  [](std::int32_t value) { return value != 0; });
  for (int axis = 0; axis < 3; ++axis) {
    result.domain_min[axis] = box_min[axis] - padding;
    result.domain_max[axis] = box_max[axis] + padding;
    result.cell_size[axis] =
        (result.domain_max[axis] - result.domain_min[axis]) / resolution[axis];
    result.inverse_cell_size[axis] = Real{1} / result.cell_size[axis];
  }

  const std::int64_t nx = resolution[0];
  const std::int64_t ny = resolution[1];
  const std::int64_t nz = resolution[2];
  const std::int64_t vertex_count = (nx + 1) * (ny + 1) * (nz + 1);
  const std::int64_t x_edge_count = nx * (ny + 1) * (nz + 1);
  const std::int64_t y_edge_count = (nx + 1) * ny * (nz + 1);
  const std::int64_t z_edge_count = (nx + 1) * (ny + 1) * nz;
  const std::int64_t node_count =
      vertex_count + 2 * (x_edge_count + y_edge_count + z_edge_count);
  std::vector<std::array<Real, 3>> node_positions(node_count);

#pragma omp parallel for schedule(static)
  for (std::int64_t index = 0; index < node_count; ++index) {
    std::array<Real, 3> grid_position{};
    if (index < vertex_count) {
      const std::int64_t z = index / ((ny + 1) * (nx + 1));
      const std::int64_t remainder = index - z * ((ny + 1) * (nx + 1));
      const std::int64_t y = remainder / (nx + 1);
      const std::int64_t x = remainder - y * (nx + 1);
      grid_position = {static_cast<Real>(x), static_cast<Real>(y),
                       static_cast<Real>(z)};
    } else if (index < vertex_count + 2 * x_edge_count) {
      const std::int64_t local = index - vertex_count;
      const std::int64_t edge = local / 2;
      const std::int64_t z = edge / ((ny + 1) * nx);
      const std::int64_t remainder = edge - z * ((ny + 1) * nx);
      const std::int64_t y = remainder / nx;
      const std::int64_t x = remainder - y * nx;
      grid_position = {static_cast<Real>(x) + (Real{1} + local % 2) / Real{3},
                       static_cast<Real>(y), static_cast<Real>(z)};
    } else if (index < vertex_count + 2 * (x_edge_count + y_edge_count)) {
      const std::int64_t local = index - vertex_count - 2 * x_edge_count;
      const std::int64_t edge = local / 2;
      const std::int64_t x = edge / ((nz + 1) * ny);
      const std::int64_t remainder = edge - x * ((nz + 1) * ny);
      const std::int64_t z = remainder / ny;
      const std::int64_t y = remainder - z * ny;
      grid_position = {static_cast<Real>(x),
                       static_cast<Real>(y) + (Real{1} + local % 2) / Real{3},
                       static_cast<Real>(z)};
    } else {
      const std::int64_t local =
          index - vertex_count - 2 * (x_edge_count + y_edge_count);
      const std::int64_t edge = local / 2;
      const std::int64_t y = edge / ((nx + 1) * nz);
      const std::int64_t remainder = edge - y * ((nx + 1) * nz);
      const std::int64_t x = remainder / nz;
      const std::int64_t z = remainder - x * nz;
      grid_position = {static_cast<Real>(x), static_cast<Real>(y),
                       static_cast<Real>(z) + (Real{1} + local % 2) / Real{3}};
    }
    for (int axis = 0; axis < 3; ++axis) {
      node_positions[index][axis] =
          result.domain_min[axis] +
          grid_position[axis] * result.cell_size[axis];
    }
  }

  result.signed_distance.resize(node_count);
#pragma omp parallel for schedule(static)
  for (std::int64_t index = 0; index < node_count; ++index) {
    result.signed_distance[index] =
        signedDistance(node_positions[index].data(), box_min, box_max,
                       thickness, solid_inside, closed_box, active_faces);
  }

  std::vector<std::array<Real, 3>> offsets;
  std::vector<Real> weights;
  integrationRule(support_radius, simulation_2d, offsets, weights);
  Real full_volume = Real{0};
  for (const Real weight : weights)
    full_volume += weight;
  result.boundary_volume.resize(node_count);
#pragma omp parallel for schedule(static)
  for (std::int64_t index = 0; index < node_count; ++index) {
    const Real distance = result.signed_distance[index];
    if (distance <= -support_radius) {
      result.boundary_volume[index] = full_volume;
      continue;
    }
    if (distance >= Real{2} * support_radius) {
      result.boundary_volume[index] = Real{0};
      continue;
    }
    Real volume = Real{0};
    for (std::size_t sample = 0; sample < offsets.size(); ++sample) {
      const Real point[3] = {node_positions[index][0] + offsets[sample][0],
                             node_positions[index][1] + offsets[sample][1],
                             node_positions[index][2] + offsets[sample][2]};
      volume +=
          weights[sample] *
          cubicExtension(signedDistance(point, box_min, box_max, thickness,
                                        solid_inside, closed_box, active_faces),
                         support_radius, simulation_2d, kernel_method);
    }
    result.boundary_volume[index] = volume;
  }

  const std::int64_t cell_count = nx * ny * nz;
  result.cells.resize(32 * cell_count);
#pragma omp parallel for schedule(static)
  for (std::int64_t cell = 0; cell < cell_count; ++cell) {
    const std::int64_t z = cell / (ny * nx);
    const std::int64_t remainder = cell - z * ny * nx;
    const std::int64_t y = remainder / nx;
    const std::int64_t x = remainder - y * nx;
    const std::int64_t corner = (nx + 1) * (ny + 1) * z + (nx + 1) * y + x;
    const std::int64_t x0 = vertex_count + 2 * (nx * (ny + 1) * z + nx * y + x);
    const std::int64_t x1 =
        vertex_count + 2 * (nx * (ny + 1) * (z + 1) + nx * y + x);
    const std::int64_t x2 =
        vertex_count + 2 * (nx * (ny + 1) * z + nx * (y + 1) + x);
    const std::int64_t x3 =
        vertex_count + 2 * (nx * (ny + 1) * (z + 1) + nx * (y + 1) + x);
    const std::int64_t y_base = vertex_count + 2 * x_edge_count;
    const std::int64_t y0 = y_base + 2 * (ny * (nz + 1) * x + ny * z + y);
    const std::int64_t y1 = y_base + 2 * (ny * (nz + 1) * (x + 1) + ny * z + y);
    const std::int64_t y2 = y_base + 2 * (ny * (nz + 1) * x + ny * (z + 1) + y);
    const std::int64_t y3 =
        y_base + 2 * (ny * (nz + 1) * (x + 1) + ny * (z + 1) + y);
    const std::int64_t z_base =
        vertex_count + 2 * (x_edge_count + y_edge_count);
    const std::int64_t z0 = z_base + 2 * (nz * (nx + 1) * y + nz * x + z);
    const std::int64_t z1 = z_base + 2 * (nz * (nx + 1) * (y + 1) + nz * x + z);
    const std::int64_t z2 = z_base + 2 * (nz * (nx + 1) * y + nz * (x + 1) + z);
    const std::int64_t z3 =
        z_base + 2 * (nz * (nx + 1) * (y + 1) + nz * (x + 1) + z);
    const std::int64_t values[32] = {corner,
                                     corner + 1,
                                     corner + nx + 1,
                                     corner + nx + 2,
                                     corner + (nx + 1) * (ny + 1),
                                     corner + (nx + 1) * (ny + 1) + 1,
                                     corner + (nx + 1) * (ny + 2),
                                     corner + (nx + 1) * (ny + 2) + 1,
                                     x0,
                                     x0 + 1,
                                     x1,
                                     x1 + 1,
                                     x2,
                                     x2 + 1,
                                     x3,
                                     x3 + 1,
                                     y0,
                                     y0 + 1,
                                     y1,
                                     y1 + 1,
                                     y2,
                                     y2 + 1,
                                     y3,
                                     y3 + 1,
                                     z0,
                                     z0 + 1,
                                     z1,
                                     z1 + 1,
                                     z2,
                                     z2 + 1,
                                     z3,
                                     z3 + 1};
    for (int local = 0; local < 32; ++local) {
      result.cells[32 * cell + local] =
          static_cast<std::int32_t>(values[local]);
    }
  }
  return result;
}

} // namespace hagelslag
