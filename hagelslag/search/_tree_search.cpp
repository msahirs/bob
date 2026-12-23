#include "hagelslag/search/_tree_search.h"

#include <span>
#include <vector>

#include "TreeNSearch.h"
#include "hagelslag/search/_neighborhood_storage.h"

namespace hagelslag {

class TreeNeighborhoodSearch::Implementation {
public:
  explicit Implementation(Real support_radius)
      : support_radius(support_radius) {}

  Real support_radius;
  tns::TreeNSearch search;
  bool initialized = false;
  int fluid_set = -1;
  int boundary_set = -1;
  std::vector<Real> sort_scratch;
  NeighborhoodStorage storage;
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

  std::span<const int> neighbors(int set_j, std::int64_t particle) {
    const tns::NeighborList list =
        search.get_neighborlist(fluid_set, set_j, static_cast<int>(particle));
    return {list.get_ptr(), static_cast<std::size_t>(list.size())};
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
  state.storage.invalidate();
}

MutableNeighborhoodData TreeNeighborhoodSearch::prepareNeighborhoodData(
    std::int64_t active_particle_count, std::vector<Real> &kernel_gradients,
    std::vector<Real> &kernel_gradient_scales, std::int64_t boundary_slot_count,
    bool gradient_correction) {
  Implementation &state = *implementation_;
  return state.storage.prepare(
      active_particle_count,
      [&](std::int64_t i) { return state.neighbors(state.fluid_set, i); },
      state.searched_boundary,
      [&](std::int64_t i) { return state.neighbors(state.boundary_set, i); },
      kernel_gradients, kernel_gradient_scales, boundary_slot_count,
      gradient_correction);
}

NeighborhoodData TreeNeighborhoodSearch::neighborhoodData() const {
  return implementation_->storage.data();
}

bool TreeNeighborhoodSearch::sort(std::int64_t active_particle_count,
                                  std::int64_t step_index,
                                  std::int64_t sort_interval,
                                  Real motion_since_sort, Real support_radius,
                                  Real *positions,
                                  std::span<Real *const> scalar_fields,
                                  std::span<Real *const> vector_fields,
                                  std::vector<int> &new_to_old) {
  Implementation &state = *implementation_;
  if (!sortIsDue(active_particle_count, step_index, state.last_sort_step,
                 sort_interval, motion_since_sort, support_radius))
    return false;
  state.ensureFluidSet(positions, active_particle_count);
  state.search.set_active_search(state.fluid_set, state.fluid_set, true);
  state.search.prepare_zsort();
  new_to_old = state.search.get_zsort_order(state.fluid_set);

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

  state.storage.invalidate();
  state.last_sort_step = step_index;
  return true;
}

} // namespace hagelslag
