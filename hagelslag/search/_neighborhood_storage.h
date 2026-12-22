#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_neighborhood_data.h"
#include "hagelslag/solvers/sph/_parallel.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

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

// Whether a search backend should re-sort. Either criterion may fire: the
// displacement one adapts to how fast the flow actually is, while the step
// interval remains a ceiling so a nearly static scene still gets re-ordered
// eventually.
inline bool sortIsDue(std::int64_t active_particle_count,
                      std::int64_t step_index, std::int64_t last_sort_step,
                      std::int64_t sort_interval, Real motion_since_sort,
                      Real support_radius) {
  const bool moved_far = support_radius > Real{0} &&
                         motion_since_sort >= Real{0.5} * support_radius;
  const bool interval_due =
      sort_interval > 0 && (step_index % sort_interval) == 0;
  return (moved_far || interval_due) && step_index != last_sort_step &&
         active_particle_count > 1;
}

// The contiguous neighbour lists and gradient buffers the solver reads,
// whichever backend found the neighbours.
class NeighborhoodStorage {
public:
  // `fluid_row(i)` and `boundary_row(i)` return the backend's neighbour list
  // of particle i as a span. `boundary_row` is only called when `has_boundary`.
  template <typename FluidRow, typename BoundaryRow>
  MutableNeighborhoodData
  prepare(std::int64_t particle_count, FluidRow &&fluid_row, bool has_boundary,
          BoundaryRow &&boundary_row, std::vector<Real> &kernel_gradients,
          std::vector<Real> &kernel_gradient_scales,
          std::int64_t boundary_slot_count, bool gradient_correction) {
    particle_count_ = particle_count;
    buildCsr(particle_count, fluid_row, fluid_offsets_, fluid_indices_);
    const std::int64_t fluid_neighbor_count = fluid_offsets_[particle_count];
    growOnly(kernel_gradients,
             static_cast<std::size_t>(3 * fluid_neighbor_count));
    fluid_gradient_ = kernel_gradients.data();
    // The scalar cache replaces the 3-vector one except under RKPM correction,
    // where the corrected gradient is not parallel to dx.
    fluid_gradient_scale_ = nullptr;
    if (!gradient_correction) {
      growOnly(kernel_gradient_scales,
               static_cast<std::size_t>(fluid_neighbor_count));
      fluid_gradient_scale_ = kernel_gradient_scales.data();
    }

    if (has_boundary) {
      buildCsr(particle_count, boundary_row, boundary_offsets_,
               boundary_indices_);
    } else {
      growOnly(boundary_offsets_, static_cast<std::size_t>(particle_count + 1));
      std::fill_n(boundary_offsets_.begin(), particle_count + 1,
                  std::int64_t{0});
    }

    // Sized per boundary contact. A volume map has no neighbour list -- every
    // particle carries one contact per body -- so the caller sizes that case.
    const std::int64_t boundary_slots = boundary_slot_count > 0
                                            ? boundary_slot_count
                                            : boundary_offsets_[particle_count];
    clearGradients(boundary_gradient_, boundary_slots);
    // Sized only when the correction is on, so it costs nothing when off.
    if (gradient_correction) {
      clearGradients(corrected_boundary_gradient_, boundary_slots);
    } else {
      corrected_boundary_gradient_.clear();
      corrected_boundary_gradient_.shrink_to_fit();
    }
    ready_ = true;
    return {fluid_gradient_, fluid_gradient_scale_, boundary_gradient_.data(),
            corrected_boundary_gradient_.empty()
                ? nullptr
                : corrected_boundary_gradient_.data()};
  }

  // The lists no longer describe the particles.
  void invalidate() { ready_ = false; }

  NeighborhoodData data() const {
    if (!ready_)
      return {};
    return {fluid_offsets_.data(),
            fluid_indices_.data(),
            fluid_gradient_,
            fluid_gradient_scale_,
            boundary_offsets_.data(),
            boundary_indices_.data(),
            boundary_gradient_.empty() ? nullptr : boundary_gradient_.data(),
            corrected_boundary_gradient_.empty()
                ? nullptr
                : corrected_boundary_gradient_.data(),
            particle_count_};
  }

private:
  // The contiguous copy is the vector-friendly solver representation and the
  // stable topology captured by differentiable step records. The counts need
  // no buffer of their own; the offsets array is scanned in place.
  template <typename Row>
  void buildCsr(std::int64_t particle_count, Row &row,
                std::vector<std::int64_t> &offsets,
                std::vector<unsigned int> &indices) {
    growOnly(offsets, static_cast<std::size_t>(particle_count + 1));
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < particle_count; ++particle)
      offsets[particle] = static_cast<std::int64_t>(row(particle).size());
    growOnly(scan_block_offsets_,
             static_cast<std::size_t>(std::max(1, omp_get_max_threads())));
    parallelExclusiveScan(offsets.data(), particle_count, offsets.data(),
                          scan_block_offsets_.data());
    growOnly(indices, static_cast<std::size_t>(offsets[particle_count]));
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      const auto source = row(particle);
      unsigned int *destination = indices.data() + offsets[particle];
      for (std::size_t entry = 0; entry < source.size(); ++entry)
        destination[entry] = static_cast<unsigned int>(source[entry]);
    }
  }

  // The density pass writes only the contacts that exist, so these do need
  // clearing -- but in parallel, not with a serial assign().
  static void clearGradients(std::vector<Real> &gradients,
                             std::int64_t slot_count) {
    growOnly(gradients, static_cast<std::size_t>(3 * slot_count));
#pragma omp parallel for schedule(static)
    for (std::int64_t entry = 0; entry < 3 * slot_count; ++entry)
      gradients[entry] = Real{0};
  }

  bool ready_ = false;
  std::int64_t particle_count_ = 0;
  Real *fluid_gradient_ = nullptr;
  Real *fluid_gradient_scale_ = nullptr;
  std::vector<Real> boundary_gradient_;
  std::vector<Real> corrected_boundary_gradient_;
  std::vector<std::int64_t> fluid_offsets_;
  std::vector<unsigned int> fluid_indices_;
  std::vector<std::int64_t> boundary_offsets_;
  std::vector<unsigned int> boundary_indices_;
  std::vector<std::int64_t> scan_block_offsets_;
};

} // namespace hagelslag
