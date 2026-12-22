#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// How rigid contacts and the wall integral treat a body's surface.
enum ContactGeometryKind : std::int32_t {
  kSolidBox = 0,
  kSampledShape = 1,
  kContainerBox = 2,
};

struct BenderBoundaryMap {
  std::array<Real, 3> box_min{};
  std::array<Real, 3> box_max{};
  std::array<Real, 3> domain_min{};
  std::array<Real, 3> domain_max{};
  std::array<std::int32_t, 3> resolution{};
  std::array<Real, 3> cell_size{};
  std::array<Real, 3> inverse_cell_size{};
  std::vector<std::int32_t> cells;
  std::vector<Real> signed_distance;
  std::vector<Real> boundary_volume;
  Real support_radius = Real{0};
  Real particle_radius = Real{0};
  Real thickness = Real{0};
  bool solid_inside = false;
  std::array<std::int32_t, 6> closed_faces{1, 1, 1, 1, 1, 1};
  std::int32_t contact_geometry_kind = kSampledShape;
  std::vector<Real> contact_local_points;
  std::vector<Real> contact_weights;
  std::vector<Real> pair_contact_local_points;
  std::vector<Real> pair_contact_weights;
};

BenderBoundaryMap
createBoxBoundaryMap(const std::array<Real, 3> &box_min,
                     const std::array<Real, 3> &box_max, Real support_radius,
                     Real particle_radius,
                     const std::array<std::int32_t, 3> &resolution,
                     bool simulation_2d, Real thickness, bool solid_inside,
                     const std::array<std::int32_t, 6> &closed_faces,
                     KernelMethod kernel_method);

} // namespace hagelslag
