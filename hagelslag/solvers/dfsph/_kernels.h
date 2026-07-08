#pragma once

#include <cmath>
#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

constexpr Real kPi = Real{3.14159265358979323846};

inline Real CubicKernel(Real r, Real h) {
  if (r >= h) return Real{0.0};
  const Real q = r / h;
  const Real k = Real{8.0} / (kPi * h * h * h);
  if (q <= Real{0.5}) return k * (Real{6.0} * q * q * q - Real{6.0} * q * q + Real{1.0});
  const Real omq = Real{1.0} - q;
  return k * Real{2.0} * omq * omq * omq;
}

inline void CubicKernelGrad(const Real* dx, Real h, Real* out) {
  const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
  if (r2 <= Real{0.0} || r2 >= h * h) {
    out[0] = out[1] = out[2] = Real{0.0};
    return;
  }
  const Real r = std::sqrt(r2);
  const Real q = r / h;
  const Real l = Real{48.0} / (kPi * h * h * h);
  Real scale = Real{0.0};
  if (q <= Real{0.5}) {
    scale = l * q * (Real{3.0} * q - Real{2.0}) / (h * r);
  } else {
    const Real omq = Real{1.0} - q;
    scale = -l * omq * omq / (h * r);
  }
  out[0] = scale * dx[0];
  out[1] = scale * dx[1];
  out[2] = scale * dx[2];
}

inline void Displacement(const Real* x, int64_t i, int64_t j, Real* dx) {
  dx[0] = x[3 * i + 0] - x[3 * j + 0];
  dx[1] = x[3 * i + 1] - x[3 * j + 1];
  dx[2] = x[3 * i + 2] - x[3 * j + 2];
}

}  // namespace hagelslag
