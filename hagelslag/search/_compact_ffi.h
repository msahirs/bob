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

// Per-step precomputed V_j * gradW_ij for every fluid-fluid neighbor entry,
// laid out CSR-style: pair_offsets has active_count+1 entries; particle i's
// entries occupy v_gradW[3*pair_offsets[i] .. 3*pair_offsets[i+1]) in the same
// order as PointSet::neighbor_list(0, i). Skipped neighbors (self, inactive,
// out-of-range) get a zero vector so the index stays aligned with the list.
// Returns nullptr if not computed for this cache. Computed once per step by the
// density-factor kernel and reused by the divergence/pressure solves.
struct PrecomputedVGradW {
  const Real* v_gradW = nullptr;      // 3 * total_pairs
  const int64_t* pair_offsets = nullptr;  // active_count + 1
  const unsigned int* neighbor_ids = nullptr;  // total_pairs, aligned with v_gradW rows
  int64_t active_count = 0;
};

PrecomputedVGradW GetPrecomputedVGradW(int64_t cache_id);

// Provides mutable storage sized for the given active_count and per-particle
// neighbor counts so a kernel can fill it in place. total_pairs must equal the
// sum of neighbor-list lengths over active particles.
struct PrecomputedVGradWStorage {
  Real* v_gradW = nullptr;
  int64_t* pair_offsets = nullptr;
  unsigned int* neighbor_ids = nullptr;
};

PrecomputedVGradWStorage PreparePrecomputedVGradW(
    int64_t cache_id, int64_t active_count, int64_t total_pairs);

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
