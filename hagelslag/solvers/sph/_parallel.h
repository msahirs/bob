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
      offsets[i] = offset;
      offset += counts[i];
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
