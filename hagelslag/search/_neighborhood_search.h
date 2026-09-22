#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "CompactNSearch.h"
#include "hagelslag/search/_tree_search.h"
#include "hagelslag/solvers/sph/_neighborhood_data.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct NeighborhoodSearchStatistics {
  double elapsed_seconds = 0.0;
  std::int64_t active_particle_count = 0;
  std::int64_t boundary_particle_count = 0;
  int thread_count = 1;
};

class NeighborhoodSearch final {
public:
  explicit NeighborhoodSearch(Real support_radius);
  ~NeighborhoodSearch();
  NeighborhoodSearch(NeighborhoodSearch &&) noexcept;
  NeighborhoodSearch &operator=(NeighborhoodSearch &&) noexcept;
  NeighborhoodSearch(const NeighborhoodSearch &) = delete;
  NeighborhoodSearch &operator=(const NeighborhoodSearch &) = delete;

  // Searches exactly the solver-owned active prefix. The current single-fluid
  // API owns an all-active model; neighborhood search does not independently
  // infer a shorter prefix from per-particle flags.
  NeighborhoodSearchStatistics
  findNeighbors(const Real *positions, std::int64_t active_particle_count,
                const Real *boundary_positions,
                std::int64_t boundary_particle_count,
                bool search_boundary_particles);

  MutableNeighborhoodData
  // `boundary_slot_count` sizes the per-contact boundary gradient buffer.
  // Particle-sample boundaries have one slot per neighbour-list edge, which
  // this class knows; a volume map has one per (body, particle), which it does
  // not, so a positive value overrides.
  // `gradient_correction` additionally sizes the buffer holding the RKPM
  // boundary contact gradients of Eq. (31), which only the boundary pressure
  // force reads.
  prepareNeighborhoodData(std::int64_t active_particle_count,
                          std::vector<Real> &kernel_gradients,
                          std::vector<Real> &kernel_gradient_scales,
                          std::int64_t boundary_slot_count = 0,
                          bool gradient_correction = false);
  NeighborhoodData neighborhoodData() const;

  // Re-sorts particles into spatial order so the neighbour gathers stay
  // cache-friendly. `motion_since_sort` is how far the fastest particle can
  // have travelled since the last sort; when it reaches a support radius the
  // ordering no longer reflects the geometry and the gathers start missing.
  // That is the criterion that matters -- a fixed step interval is only a
  // proxy for it, and a bad one, since the same interval spans very different
  // distances at different speeds and resolutions.
  //
  // Measured on a 3-D dam break (64k particles): sorting every 500 steps costs
  // 241 ms/step against 148 ms every 10, for identical solver iteration
  // counts. Purely locality. In 2-D the same sweep showed nothing, because
  // 20k particles with a dozen neighbours each stay cache-resident whatever
  // the order.
  bool sort(std::int64_t active_particle_count, std::int64_t step_index,
            std::int64_t sort_interval, Real motion_since_sort,
            Real support_radius, Real *positions,
            std::span<Real *const> scalar_fields,
            std::span<Real *const> vector_fields);

  // Selects the TreeNSearch backend instead of CompactNSearch. Read once at
  // construction from HAGELSLAG_SEARCH_BACKEND ("tree" or "compact"); tree is
  // the default because it is both faster and better balanced on the octree
  // leaves, and "compact" remains available to A/B a suspected search-side
  // difference against the original backend.
  static bool treeBackendEnabled();

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
  std::unique_ptr<TreeNeighborhoodSearch> tree_;
};

} // namespace hagelslag
