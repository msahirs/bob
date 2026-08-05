#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

constexpr Real kPi = Real{3.14159265358979323846};

// Scalar lookup tables for the cubic spline kernel, following Section 3.4 of
// Bender & Koschier 2015 and SPlisHSPlasH's PrecomputedKernel. The samples are
// normalized in q=r/h, so one immutable table serves every support radius.
// gradW(x) = x*g(q); storing g instead of a 3-D vector field keeps the table
// tiny enough to remain cache resident.
// SPlisHSPlasH: `typedef PrecomputedKernel<CubicKernel, 10000> PrecomputedCubicKernel`
// (Simulation.h), which is the kernel Simulation::init selects by default
// (ENUM_KERNEL_PRECOMPUTED_CUBIC).  Both implementations look the value up as
// 0.5*(T[pos] + T[pos+1]) without interpolating between samples, so the error is
// proportional to the step size: at 1000 the per-neighbour W error is 0.10% of
// W(0), at 10000 it is 0.010%.  The DFSPH density tolerance is 0.01-0.05%, so a
// 1000-entry table puts the kernel's own noise at or above the convergence
// target and the pressure solve grinds against its own discretisation.
constexpr unsigned int kKernelTableResolution = 10000u;

constexpr Real CubicKernelShape(Real q) {
  if (q <= Real{0.5}) {
    return Real{6} * q * q * q - Real{6} * q * q + Real{1};
  }
  const Real omq = Real{1} - q;
  return Real{2} * omq * omq * omq;
}

// h^5*g(q). Match SPlisHSPlasH's table construction at the origin: the first
// scalar gradient sample is explicitly zero because gradW(r)/r is undefined
// there.
constexpr Real CubicKernelGradientShape(Real q) {
  if (q == Real{0}) return Real{0};
  if (q <= Real{0.5}) return (Real{48} / kPi) * (Real{3} * q - Real{2});
  const Real omq = Real{1} - q;
  return -(Real{48} / kPi) * omq * omq / q;
}

template <bool Gradient>
constexpr std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)>
MakeCubicKernelTable() {
  std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)> table{};
  for (unsigned int i = 0; i < kKernelTableResolution; ++i) {
    const Real q = static_cast<Real>(i) /
        static_cast<Real>(kKernelTableResolution - 1u);
    table[i] = Gradient
        ? CubicKernelGradientShape(q)
        : (Real{8} / kPi) * CubicKernelShape(q);
  }
  if (Gradient) table[kKernelTableResolution] = Real{0};
  return table;
}

inline constexpr auto kCubicWTable = MakeCubicKernelTable<false>();
inline constexpr auto kCubicGTable = MakeCubicKernelTable<true>();

inline unsigned int CubicKernelTableIndex(Real q) {
  return std::min<unsigned int>(
      static_cast<unsigned int>(q * static_cast<Real>(kKernelTableResolution - 1u)),
      kKernelTableResolution - 2u);
}

inline Real CubicKernel(Real r, Real h) {
  if (r < Real{0} || r > h) return Real{0};
  const Real q = r / h;
  const unsigned int pos = CubicKernelTableIndex(q);
  const Real inv_h = Real{1} / h;
  const Real inv_h3 = inv_h * inv_h * inv_h;
  return Real{0.5} * (kCubicWTable[pos] + kCubicWTable[pos + 1u]) * inv_h3;
}

inline void CubicKernelGrad(const Real* dx, Real h, Real* out) {
  const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
  if (r2 <= Real{0} || r2 > h * h) {
    out[0] = out[1] = out[2] = Real{0};
    return;
  }
  const Real q = std::sqrt(r2) / h;
  const unsigned int pos = CubicKernelTableIndex(q);
  const Real inv_h = Real{1} / h;
  const Real inv_h2 = inv_h * inv_h;
  const Real inv_h5 = inv_h2 * inv_h2 * inv_h;
  const Real g = Real{0.5} * (kCubicGTable[pos] + kCubicGTable[pos + 1u]) * inv_h5;
  out[0] = g * dx[0];
  out[1] = g * dx[1];
  out[2] = g * dx[2];
}

// W(r) and gradW(x) share the norm and table index.
inline Real CubicKernelAndGrad(const Real* dx, Real h, Real* grad_out) {
  const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
  if (r2 <= Real{0} || r2 > h * h) {
    grad_out[0] = grad_out[1] = grad_out[2] = Real{0};
    if (r2 > h * h) return Real{0};
    return CubicKernel(Real{0}, h);
  }
  const Real q = std::sqrt(r2) / h;
  const unsigned int pos = CubicKernelTableIndex(q);
  const Real inv_h = Real{1} / h;
  const Real inv_h2 = inv_h * inv_h;
  const Real inv_h3 = inv_h2 * inv_h;
  const Real inv_h5 = inv_h3 * inv_h2;
  const Real g = Real{0.5} * (kCubicGTable[pos] + kCubicGTable[pos + 1u]) * inv_h5;
  grad_out[0] = g * dx[0];
  grad_out[1] = g * dx[1];
  grad_out[2] = g * dx[2];
  return Real{0.5} * (kCubicWTable[pos] + kCubicWTable[pos + 1u]) * inv_h3;
}

inline void Displacement(const Real* x, int64_t i, int64_t j, Real* dx) {
  dx[0] = x[3 * i + 0] - x[3 * j + 0];
  dx[1] = x[3 * i + 1] - x[3 * j + 1];
  dx[2] = x[3 * i + 2] - x[3 * j + 2];
}

}  // namespace hagelslag
