#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "hagelslag/solvers/sph/_neighborhood_data.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// TreeNSearch-backed neighbourhood search.
//
// CompactNSearch keeps one std::vector per particle and grows them under a
// lock-free-ish per-thread scheme; the solver then copies every list into the
// contiguous CSR it actually wants. TreeNSearch instead writes packed
// [count, n0, n1, ...] records into per-thread chunked arenas, so the CSR
// build here is a parallel memcpy from an arena rather than a gather over N
// separately allocated vectors. It also balances by octree leaf rather than by
// particle index, which is what keeps the search phase from being limited by
// whichever thread drew the densest slab of fluid.
//
// It searches in float internally. That is a property of the library, not a
// choice made here, and it only affects which pairs land inside the support
// radius -- the kernel gradients the solver consumes are still computed in
// Real from the solver's own positions. A pair within one float ulp of the
// radius may be included or dropped differently than CompactNSearch would,
// which is the same class of difference as changing the thread count.
class TreeNeighborhoodSearch final {
public:
  explicit TreeNeighborhoodSearch(Real support_radius);
  ~TreeNeighborhoodSearch();
  TreeNeighborhoodSearch(TreeNeighborhoodSearch &&) noexcept;
  TreeNeighborhoodSearch &operator=(TreeNeighborhoodSearch &&) noexcept;
  TreeNeighborhoodSearch(const TreeNeighborhoodSearch &) = delete;
  TreeNeighborhoodSearch &operator=(const TreeNeighborhoodSearch &) = delete;

  void findNeighbors(const Real *positions, std::int64_t active_particle_count,
                     const Real *boundary_positions,
                     std::int64_t boundary_particle_count,
                     bool search_boundary_particles);

  // Builds the contiguous CSR the solver reads. Mirrors
  // NeighborhoodSearch::prepareNeighborhoodData.
  MutableNeighborhoodData
  prepareNeighborhoodData(std::int64_t active_particle_count,
                          std::vector<Real> &kernel_gradients,
                          std::vector<Real> &kernel_gradient_scales,
                          std::int64_t boundary_slot_count,
                          bool gradient_correction);

  NeighborhoodData neighborhoodData() const;

  bool sort(std::int64_t active_particle_count, std::int64_t step_index,
            std::int64_t sort_interval, Real motion_since_sort,
            Real support_radius, Real *positions,
            std::span<Real *const> scalar_fields,
            std::span<Real *const> vector_fields);

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace hagelslag
