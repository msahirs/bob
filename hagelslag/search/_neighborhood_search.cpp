#include "hagelslag/search/_neighborhood_search.h"

#include <algorithm>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

class NeighborhoodSearch::Implementation {
public:
  explicit Implementation(Real support_radius)
      : support_radius(support_radius), search(support_radius) {}

  Real support_radius;
  std::int64_t active_particle_count = 0;
  std::int64_t boundary_particle_count = 0;
  CompactNSearch::NeighborhoodSearch search;
  bool initialized = false;
  std::vector<Real> fluid_volume_gradient;
  std::vector<std::int64_t> fluid_neighbor_counts;
  std::vector<std::int64_t> fluid_neighbor_offsets;
  std::vector<unsigned int> fluid_neighbor_indices;
  std::vector<std::int64_t> boundary_neighbor_offsets;
  std::vector<std::int64_t> boundary_neighbor_counts;
  std::vector<unsigned int> boundary_neighbor_indices;
  bool neighborhood_ready = false;
};

NeighborhoodSearch::NeighborhoodSearch(Real support_radius)
    : implementation_(std::make_unique<Implementation>(support_radius)) {}

NeighborhoodSearch::~NeighborhoodSearch() = default;
NeighborhoodSearch::NeighborhoodSearch(NeighborhoodSearch &&) noexcept =
    default;
NeighborhoodSearch &
NeighborhoodSearch::operator=(NeighborhoodSearch &&) noexcept = default;

NeighborhoodSearchStatistics NeighborhoodSearch::findNeighbors(
    const Real *positions, const bool *active, std::int64_t capacity,
    std::int64_t requested_active_particle_count,
    const Real *boundary_positions, std::int64_t boundary_particle_count,
    bool search_boundary_particles) {
  const std::int64_t requested_count =
      std::min(capacity, requested_active_particle_count);
  std::int64_t last_active_particle = -1;
#pragma omp parallel for reduction(max : last_active_particle) schedule(static)
  for (std::int64_t i = 0; i < requested_count; ++i) {
    if (active[i])
      last_active_particle = i;
  }
  const std::int64_t active_particle_count = last_active_particle + 1;
  const std::int64_t searched_boundary_count =
      search_boundary_particles ? boundary_particle_count : 0;

  Implementation &state = *implementation_;
  const double start_time = omp_get_wtime();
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
  state.active_particle_count = active_particle_count;
  state.boundary_particle_count = searched_boundary_count;
  state.neighborhood_ready = false;
  return {omp_get_wtime() - start_time, active_particle_count,
          boundary_particle_count, omp_get_max_threads()};
}

MutableNeighborhoodData NeighborhoodSearch::prepareNeighborhoodData(
    std::int64_t active_particle_count) {
  Implementation &state = *implementation_;
  const auto &fluid_particles = state.search.point_set(0);
  state.fluid_neighbor_counts.resize(
      static_cast<std::size_t>(active_particle_count));
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < active_particle_count;
       ++particle) {
    state.fluid_neighbor_counts[particle] = static_cast<std::int64_t>(
        fluid_particles.neighbor_list(0, static_cast<unsigned int>(particle))
            .size());
  }
  state.fluid_neighbor_offsets.resize(
      static_cast<std::size_t>(active_particle_count + 1));
  parallelExclusiveScan(state.fluid_neighbor_counts.data(),
                        active_particle_count,
                        state.fluid_neighbor_offsets.data());
  const std::int64_t fluid_neighbor_count =
      state.fluid_neighbor_offsets[active_particle_count];
  state.fluid_volume_gradient.resize(
      static_cast<std::size_t>(3 * fluid_neighbor_count));
  state.fluid_neighbor_indices.resize(
      static_cast<std::size_t>(fluid_neighbor_count));
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < active_particle_count;
       ++particle) {
    const auto &source =
        fluid_particles.neighbor_list(0, static_cast<unsigned int>(particle));
    unsigned int *destination = state.fluid_neighbor_indices.data() +
                                state.fluid_neighbor_offsets[particle];
    std::copy(source.begin(), source.end(), destination);
  }

  state.boundary_neighbor_offsets.resize(
      static_cast<std::size_t>(active_particle_count + 1));
  if (state.boundary_particle_count > 0) {
    state.boundary_neighbor_counts.resize(
        static_cast<std::size_t>(active_particle_count));
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < active_particle_count; ++i) {
      state.boundary_neighbor_counts[static_cast<std::size_t>(i)] =
          static_cast<std::int64_t>(
          fluid_particles.neighbor_list(1, static_cast<unsigned int>(i))
              .size());
    }
    parallelExclusiveScan(state.boundary_neighbor_counts.data(),
                          active_particle_count,
                          state.boundary_neighbor_offsets.data());
  } else {
    std::fill(state.boundary_neighbor_offsets.begin(),
              state.boundary_neighbor_offsets.end(), std::int64_t{0});
  }
  state.boundary_neighbor_indices.resize(static_cast<std::size_t>(
      state.boundary_neighbor_offsets[active_particle_count]));
  if (state.boundary_particle_count > 0) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < active_particle_count; ++i) {
      const auto &source =
          fluid_particles.neighbor_list(1, static_cast<unsigned int>(i));
      unsigned int *destination = state.boundary_neighbor_indices.data() +
                                  state.boundary_neighbor_offsets[i];
      std::copy(source.begin(), source.end(), destination);
    }
  }
  state.neighborhood_ready = true;
  return {state.fluid_volume_gradient.data()};
}

NeighborhoodData NeighborhoodSearch::neighborhoodData() const {
  const Implementation &state = *implementation_;
  if (!state.neighborhood_ready)
    return {};
  return {state.fluid_neighbor_offsets.data(),
          state.fluid_neighbor_indices.data(),
          state.fluid_volume_gradient.data(),
          state.boundary_neighbor_offsets.data(),
          state.boundary_neighbor_indices.data(),
          state.active_particle_count};
}

bool NeighborhoodSearch::sort(std::int64_t active_particle_count,
                              std::int64_t step_index,
                              std::int64_t sort_interval, Real *positions,
                              Real *velocities, Real *densities, Real *volumes,
                              Real *pressure_multipliers,
                              Real *divergence_multipliers, bool *active) {
  if (sort_interval <= 0 || ((step_index + 1) % sort_interval) != 0 ||
      active_particle_count <= 1) {
    return false;
  }
  Implementation &state = *implementation_;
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
  fluid_particles.sort_field(reinterpret_cast<Vector3r *>(velocities));
  fluid_particles.sort_field(densities);
  fluid_particles.sort_field(volumes);
  fluid_particles.sort_field(pressure_multipliers);
  fluid_particles.sort_field(divergence_multipliers);
  fluid_particles.sort_field(active);
  state.search = CompactNSearch::NeighborhoodSearch(state.support_radius);
  state.initialized = false;
  state.neighborhood_ready = false;
  return true;
}

} // namespace hagelslag
