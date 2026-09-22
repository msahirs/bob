#include "hagelslag/search/_tree_search.h"

#include <algorithm>
#include <vector>

#include <omp.h>

#include "TreeNSearch.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Same rationale as the CompactNSearch backend: every buffer below is fully
// overwritten before it is read, so letting std::vector value-initialise the
// span it grows into is pure serial waste inside an otherwise parallel phase.
template <typename T>
inline void growOnly(std::vector<T> &buffer, std::size_t size) {
  if (buffer.size() < size)
    buffer.resize(size);
}

} // namespace

class TreeNeighborhoodSearch::Implementation {
public:
  explicit Implementation(Real support_radius)
      : support_radius(support_radius) {}

  Real support_radius;
  tns::TreeNSearch search;
  bool initialized = false;
  int fluid_set = -1;
  int boundary_set = -1;
  std::int64_t active_particle_count = 0;
  std::int64_t boundary_particle_count = 0;

  Real *fluid_volume_gradient = nullptr;
  Real *fluid_volume_gradient_scale = nullptr;
  std::vector<Real> boundary_volume_gradient;
  std::vector<Real> boundary_volume_gradient_corrected;
  std::vector<std::int64_t> fluid_neighbor_offsets;
  std::vector<unsigned int> fluid_neighbor_indices;
  std::vector<std::int64_t> boundary_neighbor_offsets;
  std::vector<unsigned int> boundary_neighbor_indices;
  std::vector<std::int64_t> scan_block_offsets;
  std::vector<Real> sort_scratch;
  bool neighborhood_ready = false;
  bool searched_boundary = false;
  std::int64_t last_sort_step = -1;

  // The fluid set may be created by either findNeighbors or sort, whichever
  // runs first on a given model, so both go through here.
  void ensureFluidSet(const Real *positions, std::int64_t particle_count) {
    if (!initialized) {
      search.set_search_radius(support_radius);
      fluid_set =
          search.add_point_set(positions, static_cast<int>(particle_count));
      initialized = true;
      return;
    }
    search.resize_point_set(fluid_set, positions,
                            static_cast<int>(particle_count));
  }

  // Copies one TreeNSearch set-pair into CSR. The counts pass and the copy
  // pass are separated by the scan, exactly as the CompactNSearch backend
  // does, so both passes stay a flat parallel for over particles.
  void buildCsr(int set_j, std::int64_t particle_count,
                std::vector<std::int64_t> &offsets,
                std::vector<unsigned int> &indices) {
    growOnly(offsets, static_cast<std::size_t>(particle_count + 1));
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      offsets[static_cast<std::size_t>(particle)] =
          search.get_neighborlist(fluid_set, set_j,
                                  static_cast<int>(particle))
              .size();
    }
    const int scan_block_count = static_cast<int>(std::min<std::int64_t>(
        std::max(1, omp_get_max_threads()),
        std::max<std::int64_t>(particle_count, 1)));
    growOnly(scan_block_offsets, static_cast<std::size_t>(scan_block_count));
    parallelExclusiveScan(offsets.data(), particle_count, offsets.data(),
                          scan_block_offsets.data());
    growOnly(indices, static_cast<std::size_t>(
                          offsets[static_cast<std::size_t>(particle_count)]));
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      const tns::NeighborList list = search.get_neighborlist(
          fluid_set, set_j, static_cast<int>(particle));
      unsigned int *destination =
          indices.data() + offsets[static_cast<std::size_t>(particle)];
      const int *source = list.get_ptr();
      const int count = list.size();
      for (int entry = 0; entry < count; ++entry)
        destination[entry] = static_cast<unsigned int>(source[entry]);
    }
  }
};

TreeNeighborhoodSearch::TreeNeighborhoodSearch(Real support_radius)
    : implementation_(std::make_unique<Implementation>(support_radius)) {}

TreeNeighborhoodSearch::~TreeNeighborhoodSearch() = default;
TreeNeighborhoodSearch::TreeNeighborhoodSearch(
    TreeNeighborhoodSearch &&) noexcept = default;
TreeNeighborhoodSearch &
TreeNeighborhoodSearch::operator=(TreeNeighborhoodSearch &&) noexcept = default;

void TreeNeighborhoodSearch::findNeighbors(
    const Real *positions, std::int64_t active_particle_count,
    const Real *boundary_positions, std::int64_t boundary_particle_count,
    bool search_boundary_particles) {
  Implementation &state = *implementation_;
  const std::int64_t searched_boundary_count =
      search_boundary_particles ? boundary_particle_count : 0;

  state.ensureFluidSet(positions, active_particle_count);
  if (searched_boundary_count > 0) {
    if (state.boundary_set < 0) {
      state.boundary_set = state.search.add_point_set(
          boundary_positions, static_cast<int>(searched_boundary_count));
    } else {
      state.search.resize_point_set(
          state.boundary_set, boundary_positions,
          static_cast<int>(searched_boundary_count));
    }
  }
  // Re-asserted every step rather than once at construction. TreeNSearch
  // starts with *every* set pair inactive, and an inactive pair has no
  // solution storage at all -- reading its neighbour list dereferences an
  // empty vector rather than returning an empty list. The boundary set is
  // also created lazily, on whichever step first has boundary samples, so the
  // fluid-boundary pair cannot be activated once up front. Setting a flag
  // that is already set is free; getting it wrong is a segfault inside the
  // parallel CSR build.
  state.search.set_active_search(state.fluid_set, state.fluid_set, true);
  if (state.boundary_set >= 0) {
    state.search.set_active_search(state.fluid_set, state.boundary_set, true);
  }
  state.searched_boundary = state.boundary_set >= 0 && searched_boundary_count > 0;

  state.search.run();
  state.active_particle_count = active_particle_count;
  state.boundary_particle_count = searched_boundary_count;
  state.neighborhood_ready = false;
}

MutableNeighborhoodData TreeNeighborhoodSearch::prepareNeighborhoodData(
    std::int64_t active_particle_count, std::vector<Real> &kernel_gradients,
    std::vector<Real> &kernel_gradient_scales, std::int64_t boundary_slot_count,
    bool gradient_correction) {
  Implementation &state = *implementation_;

  state.buildCsr(state.fluid_set, active_particle_count,
                 state.fluid_neighbor_offsets, state.fluid_neighbor_indices);
  const std::int64_t fluid_neighbor_count =
      state.fluid_neighbor_offsets[static_cast<std::size_t>(
          active_particle_count)];

  growOnly(kernel_gradients, static_cast<std::size_t>(3 * fluid_neighbor_count));
  state.fluid_volume_gradient = kernel_gradients.data();
  if (!gradient_correction) {
    growOnly(kernel_gradient_scales,
             static_cast<std::size_t>(fluid_neighbor_count));
    state.fluid_volume_gradient_scale = kernel_gradient_scales.data();
  } else {
    state.fluid_volume_gradient_scale = nullptr;
  }

  if (state.searched_boundary) {
    state.buildCsr(state.boundary_set, active_particle_count,
                   state.boundary_neighbor_offsets,
                   state.boundary_neighbor_indices);
  } else {
    growOnly(state.boundary_neighbor_offsets,
             static_cast<std::size_t>(active_particle_count + 1));
    std::fill_n(state.boundary_neighbor_offsets.begin(),
                active_particle_count + 1, std::int64_t{0});
  }

  const std::int64_t boundary_slots =
      boundary_slot_count > 0
          ? boundary_slot_count
          : state.boundary_neighbor_offsets[static_cast<std::size_t>(
                active_particle_count)];
  growOnly(state.boundary_volume_gradient,
           static_cast<std::size_t>(3 * boundary_slots));
#pragma omp parallel for schedule(static)
  for (std::int64_t entry = 0; entry < 3 * boundary_slots; ++entry)
    state.boundary_volume_gradient[static_cast<std::size_t>(entry)] = Real{0};

  if (gradient_correction) {
    growOnly(state.boundary_volume_gradient_corrected,
             static_cast<std::size_t>(3 * boundary_slots));
#pragma omp parallel for schedule(static)
    for (std::int64_t entry = 0; entry < 3 * boundary_slots; ++entry)
      state.boundary_volume_gradient_corrected[static_cast<std::size_t>(
          entry)] = Real{0};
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

NeighborhoodData TreeNeighborhoodSearch::neighborhoodData() const {
  const Implementation &state = *implementation_;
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

bool TreeNeighborhoodSearch::sort(std::int64_t active_particle_count,
                                  std::int64_t step_index,
                                  std::int64_t sort_interval,
                                  Real motion_since_sort, Real support_radius,
                                  Real *positions,
                                  std::span<Real *const> scalar_fields,
                                  std::span<Real *const> vector_fields) {
  Implementation &state = *implementation_;
  const bool moved_far = support_radius > Real{0} &&
                         motion_since_sort >= Real{0.5} * support_radius;
  const bool interval_due =
      sort_interval > 0 && (step_index % sort_interval) == 0;
  if ((!moved_far && !interval_due) || step_index == state.last_sort_step ||
      active_particle_count <= 1) {
    return false;
  }
  state.ensureFluidSet(positions, active_particle_count);
  state.search.set_active_search(state.fluid_set, state.fluid_set, true);
  state.search.prepare_zsort();
  const std::vector<int> &new_to_old =
      state.search.get_zsort_order(state.fluid_set);

  // TreeNSearch::apply_zsort allocates a fresh swap buffer on every call, and
  // the solver calls it once per field. One reused scratch buffer here does
  // the same permutation without the per-field allocation.
  const auto permute = [&](Real *field, int stride) {
    const std::size_t count =
        static_cast<std::size_t>(active_particle_count) *
        static_cast<std::size_t>(stride);
    growOnly(state.sort_scratch, count);
#pragma omp parallel for schedule(static)
    for (std::int64_t entry = 0; entry < static_cast<std::int64_t>(count);
         ++entry)
      state.sort_scratch[static_cast<std::size_t>(entry)] = field[entry];
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < active_particle_count;
         ++particle) {
      const std::int64_t source = new_to_old[static_cast<std::size_t>(particle)];
      for (int component = 0; component < stride; ++component) {
        field[particle * stride + component] =
            state.sort_scratch[static_cast<std::size_t>(source * stride +
                                                        component)];
      }
    }
  };

  permute(positions, 3);
  for (Real *field : scalar_fields)
    permute(field, 1);
  for (Real *field : vector_fields)
    permute(field, 3);

  state.neighborhood_ready = false;
  state.last_sort_step = step_index;
  return true;
}

} // namespace hagelslag
