#include "hagelslag/search/_neighborhood_search.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

static_assert(std::is_same_v<Real, CompactNSearch::Real>,
              "solver and CompactNSearch precision must match");

class NeighborhoodSearch::Implementation {
public:
  explicit Implementation(Real support_radius)
      : support_radius(support_radius), search(support_radius) {}

  Real support_radius;
  std::int64_t active_particle_count = 0;
  std::int64_t boundary_particle_count = 0;
  CompactNSearch::NeighborhoodSearch search;
  bool initialized = false;
  Real *fluid_volume_gradient = nullptr;
  Real *fluid_volume_gradient_scale = nullptr;
  std::vector<Real> boundary_volume_gradient;
  std::vector<Real> boundary_volume_gradient_corrected;
  std::vector<std::int64_t> fluid_neighbor_offsets;
  std::vector<unsigned int> fluid_neighbor_indices;
  std::vector<std::int64_t> boundary_neighbor_offsets;
  std::vector<unsigned int> boundary_neighbor_indices;
  std::vector<std::int64_t> scan_block_offsets;
  bool neighborhood_ready = false;
  std::int64_t last_sort_step = -1;
};

bool NeighborhoodSearch::treeBackendEnabled() {
  const char *selection = std::getenv("HAGELSLAG_SEARCH_BACKEND");
  if (selection == nullptr)
    return true;
  return std::strcmp(selection, "compact") != 0;
}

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
    state.active_particle_count = active_particle_count;
    state.boundary_particle_count = searched_boundary_count;
    state.neighborhood_ready = false;
    return {omp_get_wtime() - start_time, active_particle_count,
            boundary_particle_count, omp_get_max_threads()};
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
  state.active_particle_count = active_particle_count;
  state.boundary_particle_count = searched_boundary_count;
  state.neighborhood_ready = false;
  return {omp_get_wtime() - start_time, active_particle_count,
          boundary_particle_count, omp_get_max_threads()};
}

namespace {

// std::vector::resize value-initialises whatever it grows into, serially, and
// shrinking then regrowing re-zeroes the same span again. Every buffer below
// is fully overwritten before it is read, so that zeroing is pure waste -- and
// the edge count moves every step as the flow does, so it is paid every step,
// on 140 MB of kernel gradients and 23 MB of indices, single-threaded, inside
// a phase the rest of which is parallel.
//
// Growing to a high-water mark and never shrinking makes the zero-fill happen
// only when the buffer genuinely gets bigger, which stops almost immediately.
// The logical length is the caller's `size`; the tail past it is untouched
// scratch that nothing indexes.
template <typename T>
inline void growOnly(std::vector<T> &buffer, std::size_t size) {
  if (buffer.size() < size)
    buffer.resize(size);
}

} // namespace

MutableNeighborhoodData NeighborhoodSearch::prepareNeighborhoodData(
    std::int64_t active_particle_count, std::vector<Real> &kernel_gradients,
    std::vector<Real> &kernel_gradient_scales,
    std::int64_t boundary_slot_count, bool gradient_correction) {
  Implementation &state = *implementation_;
  if (tree_ != nullptr) {
    state.neighborhood_ready = true;
    return tree_->prepareNeighborhoodData(
        active_particle_count, kernel_gradients, kernel_gradient_scales,
        boundary_slot_count, gradient_correction);
  }
  const auto &fluid_particles = state.search.point_set(0);
  const int scan_block_count = static_cast<int>(
      std::min<std::int64_t>(std::max(1, omp_get_max_threads()),
                             std::max<std::int64_t>(active_particle_count, 1)));
  growOnly(state.scan_block_offsets, static_cast<std::size_t>(scan_block_count));
  growOnly(state.fluid_neighbor_offsets,
           static_cast<std::size_t>(active_particle_count + 1));
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < active_particle_count;
       ++particle) {
    state.fluid_neighbor_offsets[particle] = static_cast<std::int64_t>(
        fluid_particles.neighbor_list(0, static_cast<unsigned int>(particle))
            .size());
  }
  // CompactNSearch's per-particle vectors are retained for the next search so
  // their allocations can be reused. The contiguous copy is intentional: it
  // is the vector-friendly solver representation and the stable topology
  // captured by differentiable step records. Counts, however, need no second
  // N-sized buffer; the offsets array is scanned in place.
  parallelExclusiveScan(
      state.fluid_neighbor_offsets.data(), active_particle_count,
      state.fluid_neighbor_offsets.data(), state.scan_block_offsets.data());
  const std::int64_t fluid_neighbor_count =
      state.fluid_neighbor_offsets[active_particle_count];
  growOnly(kernel_gradients, static_cast<std::size_t>(3 * fluid_neighbor_count));
  state.fluid_volume_gradient = kernel_gradients.data();
  // The scalar cache replaces the 3-vector one except under RKPM correction,
  // where the corrected gradient is not parallel to dx.
  if (!gradient_correction) {
    growOnly(kernel_gradient_scales,
             static_cast<std::size_t>(fluid_neighbor_count));
    state.fluid_volume_gradient_scale = kernel_gradient_scales.data();
  } else {
    state.fluid_volume_gradient_scale = nullptr;
  }
  growOnly(state.fluid_neighbor_indices,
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

  growOnly(state.boundary_neighbor_offsets,
           static_cast<std::size_t>(active_particle_count + 1));
  if (state.boundary_particle_count > 0) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < active_particle_count; ++i) {
      state.boundary_neighbor_offsets[static_cast<std::size_t>(i)] =
          static_cast<std::int64_t>(
              fluid_particles.neighbor_list(1, static_cast<unsigned int>(i))
                  .size());
    }
    parallelExclusiveScan(state.boundary_neighbor_offsets.data(),
                          active_particle_count,
                          state.boundary_neighbor_offsets.data(),
                          state.scan_block_offsets.data());
  } else {
    // Only the logical prefix, not the grown-out tail.
    std::fill_n(state.boundary_neighbor_offsets.begin(),
                active_particle_count + 1, std::int64_t{0});
  }
  growOnly(state.boundary_neighbor_indices,
           static_cast<std::size_t>(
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
  // Sized per boundary contact. A volume map has no neighbour list -- every
  // particle carries one contact per body -- so the caller sizes that case,
  // which it can only do once the boundary model is known.
  const std::int64_t boundary_slots =
      boundary_slot_count > 0
          ? boundary_slot_count
          : state.boundary_neighbor_offsets[active_particle_count];
  // The density pass writes only the contacts that exist, so this one does
  // need clearing -- but in parallel, not with a serial assign().
  growOnly(state.boundary_volume_gradient,
           static_cast<std::size_t>(3 * boundary_slots));
#pragma omp parallel for schedule(static)
  for (std::int64_t entry = 0; entry < 3 * boundary_slots; ++entry)
    state.boundary_volume_gradient[static_cast<std::size_t>(entry)] = Real{0};
  // Sized only when the correction is on, so it costs nothing when off.
  if (gradient_correction) {
    growOnly(state.boundary_volume_gradient_corrected,
             static_cast<std::size_t>(3 * boundary_slots));
#pragma omp parallel for schedule(static)
    for (std::int64_t entry = 0; entry < 3 * boundary_slots; ++entry)
      state.boundary_volume_gradient_corrected[static_cast<std::size_t>(entry)] =
          Real{0};
  } else {
    state.boundary_volume_gradient_corrected.clear();
    state.boundary_volume_gradient_corrected.shrink_to_fit();
  }
  state.neighborhood_ready = true;
  return {state.fluid_volume_gradient,
          state.fluid_volume_gradient_scale,
          state.boundary_volume_gradient.data(),
          state.boundary_volume_gradient_corrected.empty()
              ? nullptr
              : state.boundary_volume_gradient_corrected.data()};
}

NeighborhoodData NeighborhoodSearch::neighborhoodData() const {
  const Implementation &state = *implementation_;
  if (tree_ != nullptr)
    return state.neighborhood_ready ? tree_->neighborhoodData()
                                    : NeighborhoodData{};
  if (!state.neighborhood_ready)
    return {};
  return {state.fluid_neighbor_offsets.data(),
          state.fluid_neighbor_indices.data(),
          state.fluid_volume_gradient,
          state.fluid_volume_gradient_scale,
          state.boundary_neighbor_offsets.data(),
          state.boundary_neighbor_indices.data(),
          state.boundary_volume_gradient.empty()
              ? nullptr
              : state.boundary_volume_gradient.data(),
          state.boundary_volume_gradient_corrected.empty()
              ? nullptr
              : state.boundary_volume_gradient_corrected.data(),
          state.active_particle_count};
}

bool NeighborhoodSearch::sort(std::int64_t active_particle_count,
                              std::int64_t step_index,
                              std::int64_t sort_interval,
                              Real motion_since_sort, Real support_radius,
                              Real *positions,
                              std::span<Real *const> scalar_fields,
                              std::span<Real *const> vector_fields) {
  Implementation &state = *implementation_;
  if (tree_ != nullptr) {
    const bool sorted =
        tree_->sort(active_particle_count, step_index, sort_interval,
                    motion_since_sort, support_radius, positions,
                    scalar_fields, vector_fields);
    if (sorted)
      state.neighborhood_ready = false;
    return sorted;
  }
  // Either criterion may fire: the displacement one adapts to how fast the
  // flow actually is, while the step interval remains a ceiling so a nearly
  // static scene still gets re-ordered eventually.
  const bool moved_far =
      support_radius > Real{0} && motion_since_sort >= Real{0.5} * support_radius;
  const bool interval_due =
      sort_interval > 0 && (step_index % sort_interval) == 0;
  if ((!moved_far && !interval_due) || step_index == state.last_sort_step ||
      active_particle_count <= 1) {
    return false;
  }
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
  state.search = CompactNSearch::NeighborhoodSearch(state.support_radius);
  state.initialized = false;
  state.neighborhood_ready = false;
  state.last_sort_step = step_index;
  return true;
}

} // namespace hagelslag
