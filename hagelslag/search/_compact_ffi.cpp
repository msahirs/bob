#include "hagelslag/search/_compact_ffi.h"

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <omp.h>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {
namespace {

struct SearchCache {
  Real radius = Real{0.0};
  int64_t active_count = 0;
  int64_t boundary_count = -1;
  std::unique_ptr<CompactNSearch::NeighborhoodSearch> search;
  bool initialized = false;
  std::vector<Real> v_gradW;
  std::vector<int64_t> v_gradW_offsets;
  std::vector<unsigned int> neighbor_ids;
  int64_t v_gradW_active_count = 0;
  bool v_gradW_ready = false;
};

std::mutex g_cache_mutex;
// Indirection keeps an individual cache address stable when another solver
// inserts a cache and unordered_map rehashes.
std::unordered_map<int64_t, std::unique_ptr<SearchCache>> g_caches;

void Reset(SearchCache& cache, Real radius, int64_t boundary_count) {
  cache.radius = radius;
  cache.active_count = 0;
  cache.boundary_count = boundary_count;
  cache.search = std::make_unique<CompactNSearch::NeighborhoodSearch>(radius);
  cache.initialized = false;
}

SearchCache& Cache(int64_t cache_id, Real radius, int64_t boundary_count) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  std::unique_ptr<SearchCache>& entry = g_caches[cache_id];
  if (!entry) entry = std::make_unique<SearchCache>();
  SearchCache& cache = *entry;
  const bool boundary_topology_changed =
      (cache.boundary_count <= 0 && boundary_count > 0) ||
      (cache.boundary_count > 0 && boundary_count <= 0);
  if (!cache.search || cache.radius != radius || boundary_topology_changed) {
    Reset(cache, radius, boundary_count);
  }
  return cache;
}

SearchCache* CacheIfReady(int64_t cache_id) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto it = g_caches.find(cache_id);
  if (it == g_caches.end() || !it->second->search || !it->second->initialized) {
    return nullptr;
  }
  return it->second.get();
}

}  // namespace

SearchStats UpdateNeighborhoodSearch(
    int64_t cache_id,
    Real support_radius,
    const Real* positions,
    const bool* active,
    int64_t capacity,
    int64_t requested_active_count,
    const Real* boundary_positions,
    int64_t boundary_count,
    bool include_boundary_point_set) {
  SearchStats stats;
  stats.active_count = CountActive(active, capacity, requested_active_count);
  stats.boundary_count = boundary_count;
  stats.threads = omp_get_max_threads();

  const int64_t search_boundary_count = include_boundary_point_set ? boundary_count : 0;
  SearchCache& cache = Cache(cache_id, support_radius, search_boundary_count);
  const double t0 = omp_get_wtime();
  if (!cache.initialized) {
    cache.search->add_point_set(positions, static_cast<std::size_t>(stats.active_count), true, true, true);
    if (search_boundary_count > 0) {
      cache.search->add_point_set(boundary_positions, static_cast<std::size_t>(search_boundary_count), false, false, true);
    }
    cache.initialized = true;
  } else {
    cache.search->resize_point_set(0, positions, static_cast<std::size_t>(stats.active_count));
    if (search_boundary_count > 0) {
      cache.search->resize_point_set(1, boundary_positions, static_cast<std::size_t>(search_boundary_count));
    }
  }
  cache.search->find_neighbors();
  cache.active_count = stats.active_count;
  cache.boundary_count = search_boundary_count;
  cache.v_gradW_ready = false;
  stats.search_seconds = omp_get_wtime() - t0;
  return stats;
}

CompactNSearch::PointSet const* FluidPointSet(int64_t cache_id) {
  SearchCache* cache = CacheIfReady(cache_id);
  if (cache == nullptr) return nullptr;
  return &cache->search->point_set(0);
}

void ReleaseNeighborhoodCache(int64_t cache_id) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  g_caches.erase(cache_id);
}

PrecomputedVGradWStorage PreparePrecomputedVGradW(
    int64_t cache_id, int64_t active_count, int64_t total_pairs) {
  SearchCache* cache = CacheIfReady(cache_id);
  if (cache == nullptr) return {};
  cache->v_gradW.resize(static_cast<size_t>(3 * total_pairs));
  cache->v_gradW_offsets.resize(static_cast<size_t>(active_count + 1));
  cache->neighbor_ids.resize(static_cast<size_t>(total_pairs));
  cache->v_gradW_active_count = active_count;
  cache->v_gradW_ready = true;
  return {cache->v_gradW.data(), cache->v_gradW_offsets.data(),
          cache->neighbor_ids.data()};
}

PrecomputedVGradW GetPrecomputedVGradW(int64_t cache_id) {
  SearchCache* cache = CacheIfReady(cache_id);
  if (cache == nullptr || !cache->v_gradW_ready) return {};
  return {cache->v_gradW.data(), cache->v_gradW_offsets.data(), cache->neighbor_ids.data(),
          cache->v_gradW_active_count};
}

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
    bool* active) {
  if (sort_interval <= 0 || ((step_index + 1) % sort_interval) != 0 || active_count <= 1) {
    return false;
  }
  SearchCache& cache = Cache(cache_id, support_radius, 0);
  if (!cache.initialized) {
    cache.search->add_point_set(positions, static_cast<std::size_t>(active_count), true, true, true);
    cache.initialized = true;
  } else {
    cache.search->resize_point_set(0, positions, static_cast<std::size_t>(active_count));
  }
  cache.search->z_sort();
  auto const& ps = cache.search->point_set(0);
  ps.sort_field(reinterpret_cast<Vec3*>(positions));
  ps.sort_field(reinterpret_cast<Vec3*>(velocities));
  ps.sort_field(densities);
  ps.sort_field(volumes);
  ps.sort_field(pressure_rho2);
  ps.sort_field(pressure_rho2_v);
  ps.sort_field(active);
  cache.search.reset();
  cache.initialized = false;
  cache.active_count = active_count;
  cache.boundary_count = -1;
  return true;
}

}  // namespace hagelslag
