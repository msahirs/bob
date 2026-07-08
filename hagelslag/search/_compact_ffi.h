#pragma once

#include <cstdint>

#include "CompactNSearch.h"
#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

struct SearchStats {
  double search_seconds = 0.0;
  int64_t active_count = 0;
  int64_t boundary_count = 0;
  int threads = 1;
};

SearchStats UpdateNeighborhoodSearch(
    int64_t cache_id,
    Real support_radius,
    const Real* positions,
    const bool* active,
    int64_t capacity,
    int64_t requested_active_count,
    const Real* boundary_positions,
    int64_t boundary_count,
    bool include_boundary_point_set);

CompactNSearch::PointSet const* FluidPointSet(int64_t cache_id);

bool SortParticleFields(
    int64_t cache_id,
    Real support_radius,
    int64_t active_count,
    int64_t step_index,
    int64_t sort_interval,
    Real* positions,
    Real* velocities,
    Real* densities,
    Real* masses,
    Real* volumes,
    Real* factors,
    Real* pressure_rho2,
    Real* pressure_rho2_v,
    bool* active);

}  // namespace hagelslag
