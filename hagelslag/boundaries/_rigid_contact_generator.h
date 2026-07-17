#pragma once

#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

int SolveNativeRigidContacts(
    const int32_t* geometry_kind,
    const Real* local_bounds_min,
    const Real* local_bounds_max,
    const int32_t* closed_faces,
    const Real* contact_local_points,
    const Real* contact_weights,
    const int32_t* contact_point_offsets,
    const Real* pair_contact_local_points,
    const Real* pair_contact_weights,
    const int32_t* pair_contact_point_offsets,
    const Real* map_domain_min,
    const Real* map_domain_max,
    const int32_t* map_resolution,
    const Real* map_cell_size,
    const Real* map_inv_cell_size,
    const int32_t* map_cell_offsets,
    const int32_t* map_cells,
    const int32_t* signed_distance_node_offsets,
    const Real* signed_distance_nodes,
    int64_t body_count,
    const Real* position,
    const Real* rotation,
    const Real* inverse_mass,
    const Real* world_inertia_inverse,
    Real* velocity,
    Real* angular_velocity,
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics);

}  // namespace hagelslag
