#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hagelslag {

// Follows a reordering of the elements. `values` has the same number of entries
// for every element, and `new_to_old[i]` is the former index of element i.
template <typename T>
void reorder(std::vector<T> &values, const std::vector<int> &new_to_old) {
  const std::int64_t count = static_cast<std::int64_t>(new_to_old.size());
  if (count == 0 || values.empty() || values.size() % new_to_old.size() != 0)
    return;
  const std::int64_t stride = static_cast<std::int64_t>(values.size()) / count;
  const std::vector<T> old(values);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i)
    for (std::int64_t k = 0; k < stride; ++k)
      values[stride * i + k] = old[stride * new_to_old[i] + k];
}

} // namespace hagelslag
