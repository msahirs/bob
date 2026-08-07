#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "Config.h"
#include "xla/ffi/api/ffi.h"

namespace hagelslag {

namespace xffi = xla::ffi;
using Real = CompactNSearch::Real;

#ifdef USE_DOUBLE
inline constexpr xffi::DataType XffiReal = xffi::F64;
#else
inline constexpr xffi::DataType XffiReal = xffi::F32;
#endif

struct Vec3 {
  Real x;
  Real y;
  Real z;
};

struct SolverConfig {
  Real support_radius = Real{0};
  Real density0 = Real{1000};
  Real viscosity = Real{0};
  Real boundary_viscosity = Real{0};
  Real max_error_percent = Real{0};
  Real particle_diameter = Real{0};
  Real cfl_factor = Real{1};
  Real jacobi_omega = Real{0.5};
  Real dt_min = Real{0};
  Real dt_max = Real{0};
  Real gravity[3] = {Real{0}, Real{-9.81}, Real{0}};
  int64_t active_count = 0;
  int64_t max_iterations = 100;
  int64_t min_iterations = 1;
  int64_t warmstart = 1;
  int64_t sort_interval = 0;
  // Selected non-pressure force models (0 = none). Mirrors SPlisHSPlasH's
  // per-fluid-model method selection; the compiled step dispatches by id.
  int64_t viscosity_method = 1;  // 1 = standard XSPH
};
//o
inline xffi::Error CheckVec3(xffi::BufferR2<XffiReal> x, const char* name) {
  auto dims = x.dimensions();
  if (dims.size() != 2 || dims[1] != 3) {
    return xffi::Error::InvalidArgument(std::string(name) + " must have shape [N, 3]");
  }
  return xffi::Error::Success();
}

inline int64_t CountActive(const bool* active, int64_t capacity, int64_t requested) {
  const int64_t n = std::min<int64_t>(capacity, requested);
  int64_t last = -1;
  #pragma omp parallel for reduction(max:last) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    if (active[i]) last = i;
  }
  return last + 1;
}

template <typename T>
inline void Copy1(const T* in, T* out, int64_t n) {
  if (in == out) return;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) out[i] = in[i];
}

inline void Copy3(const Real* in, Real* out, int64_t n) {
  if (in == out) return;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < 3 * n; ++i) out[i] = in[i];
}

}  // namespace hagelslag
