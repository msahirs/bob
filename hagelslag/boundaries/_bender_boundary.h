#pragma once

#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

struct BenderBoundaryView {
  const Real* rigid_position = nullptr;
  const Real* rigid_rotation = nullptr;
  const Real* rigid_velocity = nullptr;
  const Real* rigid_angular_velocity = nullptr;
  const Real* box_min = nullptr;
  const Real* box_max = nullptr;
  const Real* map_domain_min = nullptr;
  const Real* map_domain_max = nullptr;
  const int32_t* map_resolution = nullptr;
  const Real* map_cell_size = nullptr;
  const Real* map_inv_cell_size = nullptr;
  const int32_t* map_cells = nullptr;
  const Real* signed_distance_nodes = nullptr;
  const Real* volume_nodes = nullptr;
  Real support_radius = Real{0};
  Real particle_radius = Real{0};
  Real map_thickness = Real{0};
  bool solid_inside = false;
  bool closed_faces[6] = {true, true, true, true, true, true};
};

// positions/velocities are copied through unchanged. Boundary geometry is
// returned for both fluid-side and penetrated queries; nonpenetration is the
// responsibility of the conservative interface solve.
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
    Real* diagnostics);

}  // namespace hagelslag
