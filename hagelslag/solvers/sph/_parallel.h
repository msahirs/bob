#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

inline void parallelExclusiveScan(const std::int64_t *counts,
                                  std::int64_t count, std::int64_t *offsets) {
  if (count == 0) {
    offsets[0] = 0;
    return;
  }
  const int thread_count = static_cast<int>(
      std::min<std::int64_t>(std::max(1, omp_get_max_threads()), count));
  const std::int64_t block_size = (count + thread_count - 1) / thread_count;
  std::vector<std::int64_t> block_offsets(thread_count, 0);
#pragma omp parallel for schedule(static) num_threads(thread_count)
  for (int block = 0; block < thread_count; ++block) {
    const std::int64_t begin = static_cast<std::int64_t>(block) * block_size;
    const std::int64_t end = std::min(begin + block_size, count);
    for (std::int64_t i = begin; i < end; ++i)
      block_offsets[block] += counts[i];
  }
  std::int64_t total = 0;
  for (int block = 0; block < thread_count; ++block) {
    const std::int64_t block_sum = block_offsets[block];
    block_offsets[block] = total;
    total += block_sum;
  }
#pragma omp parallel for schedule(static) num_threads(thread_count)
  for (int block = 0; block < thread_count; ++block) {
    const std::int64_t begin = static_cast<std::int64_t>(block) * block_size;
    const std::int64_t end = std::min(begin + block_size, count);
    std::int64_t offset = block_offsets[block];
    for (std::int64_t i = begin; i < end; ++i) {
      offsets[i] = offset;
      offset += counts[i];
    }
  }
  offsets[count] = total;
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
