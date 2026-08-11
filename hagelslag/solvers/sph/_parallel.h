#pragma once

#include <algorithm>
#include <cstdint>

#include <omp.h>

#include "hagelslag/solvers/sph/_neighborhood_data.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct ParticleRange {
  std::int64_t begin = 0;
  std::int64_t end = 0;
};

// Split contiguous Z-order particle ranges by their actual CSR neighbour work
// instead of particle count. A small per-particle weight accounts for stores
// and boundary work, while the CSR edge count balances the dominant gathers.
// This is called inside an existing OpenMP team and costs two binary searches
// per thread, not a scheduling decision per particle.
inline ParticleRange neighborBalancedParticleRange(
    const NeighborhoodData &neighborhood, std::int64_t particle_count,
    std::int64_t particle_weight = 8) {
  const int thread = omp_get_thread_num();
  const int thread_count = omp_get_num_threads();
  if (thread_count <= 1 || particle_count <= 1 ||
      neighborhood.fluid_neighbor_offsets == nullptr) {
    return {0, particle_count};
  }
  const auto *fluid_offsets = neighborhood.fluid_neighbor_offsets;
  const auto *boundary_offsets = neighborhood.boundary_neighbor_offsets;
  const auto edge_work = [&](std::int64_t particle) {
    return fluid_offsets[particle] +
           (boundary_offsets != nullptr ? boundary_offsets[particle] : 0);
  };
  const std::int64_t total_work =
      edge_work(particle_count) + particle_weight * particle_count;
  const auto partition = [&](int partition_index) {
    const std::int64_t target =
        (total_work * partition_index + thread_count - 1) / thread_count;
    std::int64_t first = 0;
    std::int64_t last = particle_count;
    while (first < last) {
      const std::int64_t middle = first + (last - first) / 2;
      const std::int64_t work = edge_work(middle) + particle_weight * middle;
      if (work < target)
        first = middle + 1;
      else
        last = middle;
    }
    return first;
  };
  return {partition(thread), partition(thread + 1)};
}

inline void parallelExclusiveScan(const std::int64_t *counts,
                                  std::int64_t count, std::int64_t *offsets,
                                  std::int64_t *block_offsets) {
  if (count == 0) {
    offsets[0] = 0;
    return;
  }
  const int thread_count = static_cast<int>(
      std::min<std::int64_t>(std::max(1, omp_get_max_threads()), count));
  const std::int64_t block_size = (count + thread_count - 1) / thread_count;
#pragma omp parallel num_threads(thread_count)
  {
    const int block = omp_get_thread_num();
    const std::int64_t begin = static_cast<std::int64_t>(block) * block_size;
    const std::int64_t end = std::min(begin + block_size, count);
    std::int64_t block_sum = 0;
    for (std::int64_t i = begin; i < end; ++i)
      block_sum += counts[i];
    block_offsets[block] = block_sum;
#pragma omp barrier
#pragma omp single
    {
      std::int64_t total = 0;
      for (int current_block = 0; current_block < thread_count;
           ++current_block) {
        const std::int64_t current_sum = block_offsets[current_block];
        block_offsets[current_block] = total;
        total += current_sum;
      }
      offsets[count] = total;
    }
#pragma omp barrier
    std::int64_t offset = block_offsets[block];
    for (std::int64_t i = begin; i < end; ++i) {
      const std::int64_t current_count = counts[i];
      offsets[i] = offset;
      offset += current_count;
    }
  }
}

template <typename Value>
inline void copyParticleField(const Value *source, Value *destination,
                              std::int64_t count) {
  if (source == destination)
    return;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i)
    destination[i] = source[i];
}

inline void copyVectorField(const Real *source, Real *destination,
                            std::int64_t count) {
  if (source == destination)
    return;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < 3 * count; ++i)
    destination[i] = source[i];
}

} // namespace hagelslag
