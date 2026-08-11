#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "CompactNSearch.h"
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
  prepareNeighborhoodData(std::int64_t active_particle_count,
                          std::vector<Real> &kernel_gradients);
  NeighborhoodData neighborhoodData() const;

  bool sort(std::int64_t active_particle_count, std::int64_t step_index,
            std::int64_t sort_interval, Real *positions,
            std::span<Real *const> scalar_fields,
            std::span<Real *const> vector_fields);

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace hagelslag
