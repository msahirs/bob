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

// Releases the native neighbor search and its precomputed DFSPH rows when the
// owning solver is disposed.
void ReleaseNeighborhoodCache(int64_t cache_id);

// V_j*gradW_ij values computed from the scalar g(q) lookup table once per
// step. Flat neighbor ids share the same offsets so the hot solver sweeps can
// read contiguous streams.
struct PrecomputedVGradW {
  const Real* values = nullptr;
  const int64_t* offsets = nullptr;
  const unsigned int* neighbor_ids = nullptr;
  int64_t active_count = 0;
};

struct PrecomputedVGradWStorage {
  Real* values = nullptr;
  int64_t* offsets = nullptr;
  unsigned int* neighbor_ids = nullptr;
};

PrecomputedVGradWStorage PreparePrecomputedVGradW(
    int64_t cache_id, int64_t active_count, int64_t total_pairs);
PrecomputedVGradW GetPrecomputedVGradW(int64_t cache_id);

bool SortParticleFields(
    int64_t cache_id,
    Real support_radius,
    int64_t active_count,
    int64_t step_index,
    int64_t sort_interval,
    Real* positions,
    Real* velocities,
    Real* densities,
    Real* volumes,
    Real* pressure_rho2,
    Real* pressure_rho2_v,
    bool* active);

}  // namespace hagelslag
