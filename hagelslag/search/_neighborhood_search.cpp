#include "hagelslag/search/_neighborhood_search.h"

#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "hagelslag/search/_neighborhood_storage.h"

namespace hagelslag {

static_assert(std::is_same_v<Real, CompactNSearch::Real>,
              "solver and CompactNSearch precision must match");

class NeighborhoodSearch::Implementation {
public:
  explicit Implementation(Real support_radius)
      : support_radius(support_radius), search(support_radius) {}

  Real support_radius;
  std::int64_t boundary_particle_count = 0;
  CompactNSearch::NeighborhoodSearch search;
  bool initialized = false;
  NeighborhoodStorage storage;
  std::int64_t last_sort_step = -1;
};

namespace {

// HAGELSLAG_SEARCH_BACKEND selects "tree" or "compact". Tree is the default
// because it is both faster and better balanced on the octree leaves;
// "compact" remains available to A/B a suspected search-side difference
// against the original backend.
bool treeBackendEnabled() {
  const char *selection = std::getenv("HAGELSLAG_SEARCH_BACKEND");
  if (selection == nullptr)
    return true;
  return std::strcmp(selection, "compact") != 0;
}

} // namespace

NeighborhoodSearch::NeighborhoodSearch(Real support_radius)
    : implementation_(std::make_unique<Implementation>(support_radius)),
      tree_(treeBackendEnabled()
                ? std::make_unique<TreeNeighborhoodSearch>(support_radius)
                : nullptr) {}

NeighborhoodSearch::~NeighborhoodSearch() = default;
NeighborhoodSearch::NeighborhoodSearch(NeighborhoodSearch &&) noexcept =
    default;
NeighborhoodSearch &
NeighborhoodSearch::operator=(NeighborhoodSearch &&) noexcept = default;

NeighborhoodSearchStatistics NeighborhoodSearch::findNeighbors(
    const Real *positions, std::int64_t active_particle_count,
    const Real *boundary_positions, std::int64_t boundary_particle_count,
    bool search_boundary_particles) {
  const std::int64_t searched_boundary_count =
      search_boundary_particles ? boundary_particle_count : 0;

  Implementation &state = *implementation_;
  const double start_time = omp_get_wtime();
  if (tree_ != nullptr) {
    tree_->findNeighbors(positions, active_particle_count, boundary_positions,
                         boundary_particle_count, search_boundary_particles);
    return {omp_get_wtime() - start_time, boundary_particle_count,
            omp_get_max_threads()};
  }
  if (!state.initialized) {
    state.search.add_point_set(positions,
                               static_cast<std::size_t>(active_particle_count),
                               true, true, true);
    if (searched_boundary_count > 0) {
      state.search.add_point_set(
          boundary_positions, static_cast<std::size_t>(searched_boundary_count),
          false, false, true);
    }
    state.initialized = true;
  } else {
    state.search.resize_point_set(
        0, positions, static_cast<std::size_t>(active_particle_count));
    if (searched_boundary_count > 0) {
      state.search.resize_point_set(
          1, boundary_positions,
          static_cast<std::size_t>(searched_boundary_count));
    }
  }
  state.search.find_neighbors();
  state.boundary_particle_count = searched_boundary_count;
  state.storage.invalidate();
  return {omp_get_wtime() - start_time, boundary_particle_count,
          omp_get_max_threads()};
}

MutableNeighborhoodData NeighborhoodSearch::prepareNeighborhoodData(
    std::int64_t active_particle_count, std::vector<Real> &kernel_gradients,
    std::vector<Real> &kernel_gradient_scales,
    std::int64_t boundary_slot_count, bool gradient_correction) {
  if (tree_ != nullptr) {
    return tree_->prepareNeighborhoodData(
        active_particle_count, kernel_gradients, kernel_gradient_scales,
        boundary_slot_count, gradient_correction);
  }
  Implementation &state = *implementation_;
  const auto &fluid_particles = state.search.point_set(0);
  const auto neighbors = [&](unsigned int set, std::int64_t particle) {
    return std::span<const unsigned int>(
        fluid_particles.neighbor_list(set, static_cast<unsigned int>(particle)));
  };
  return state.storage.prepare(
      active_particle_count, [&](std::int64_t i) { return neighbors(0, i); },
      state.boundary_particle_count > 0,
      [&](std::int64_t i) { return neighbors(1, i); }, kernel_gradients,
      kernel_gradient_scales, boundary_slot_count, gradient_correction);
}

NeighborhoodData NeighborhoodSearch::neighborhoodData() const {
  return tree_ != nullptr ? tree_->neighborhoodData()
                          : implementation_->storage.data();
}

bool NeighborhoodSearch::sort(std::int64_t active_particle_count,
                              std::int64_t step_index,
                              std::int64_t sort_interval,
                              Real motion_since_sort, Real support_radius,
                              Real *positions,
                              std::span<Real *const> scalar_fields,
                              std::span<Real *const> vector_fields,
                              std::vector<int> &new_to_old) {
  if (tree_ != nullptr)
    return tree_->sort(active_particle_count, step_index, sort_interval,
                       motion_since_sort, support_radius, positions,
                       scalar_fields, vector_fields, new_to_old);
  Implementation &state = *implementation_;
  if (!sortIsDue(active_particle_count, step_index, state.last_sort_step,
                 sort_interval, motion_since_sort, support_radius))
    return false;
  if (!state.initialized) {
    state.search.add_point_set(positions,
                               static_cast<std::size_t>(active_particle_count),
                               true, true, true);
    state.initialized = true;
  } else {
    state.search.resize_point_set(
        0, positions, static_cast<std::size_t>(active_particle_count));
  }
  state.search.z_sort();
  const auto &fluid_particles = state.search.point_set(0);
  fluid_particles.sort_field(reinterpret_cast<Vector3r *>(positions));
  for (Real *field : scalar_fields)
    fluid_particles.sort_field(field);
  for (Real *field : vector_fields)
    fluid_particles.sort_field(reinterpret_cast<Vector3r *>(field));
  new_to_old.resize(static_cast<std::size_t>(active_particle_count));
  std::iota(new_to_old.begin(), new_to_old.end(), 0);
  fluid_particles.sort_field(new_to_old.data());
  state.search = CompactNSearch::NeighborhoodSearch(state.support_radius);
  state.initialized = false;
  state.storage.invalidate();
  state.last_sort_step = step_index;
  return true;
}

} // namespace hagelslag
