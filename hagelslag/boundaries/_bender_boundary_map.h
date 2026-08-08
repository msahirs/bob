#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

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
  std::int32_t contact_geometry_kind = 1;
  std::vector<Real> contact_local_points;
  std::vector<Real> contact_weights;
  std::vector<Real> pair_contact_local_points;
  std::vector<Real> pair_contact_weights;
};

// Complete native description of one Bender boundary body. The volume map and
// rigid state travel together so the simulation has one authoritative body
// object instead of parallel Python and C++ state paths.
struct BenderBoundaryBody {
  BenderBoundaryMap boundary_map;
  std::array<Real, 3> position{};
  std::array<Real, 9> rotation{Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                               Real{0}, Real{0}, Real{0}, Real{1}};
  std::array<Real, 3> velocity{};
  std::array<Real, 3> angular_velocity{};
  bool dynamic = false;
  Real inverse_mass = Real{0};
  std::array<Real, 9> local_inverse_inertia{};
  Real maximum_distance = Real{0};
};

BenderBoundaryMap
createBoxBoundaryMap(const std::array<Real, 3> &box_min,
                     const std::array<Real, 3> &box_max, Real support_radius,
                     Real particle_radius,
                     const std::array<std::int32_t, 3> &resolution,
                     bool simulation_2d, Real thickness, bool solid_inside,
                     const std::array<std::int32_t, 6> &closed_faces);

} // namespace hagelslag
