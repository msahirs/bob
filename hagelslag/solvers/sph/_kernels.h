#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

constexpr Real kPi = Real{3.14159265358979323846};

// Scalar lookup tables for the cubic spline kernel, following Section 3.4 of
// Bender & Koschier 2015 and SPlisHSPlasH's PrecomputedKernel. The samples are
// normalized in q=r/h, so one immutable table serves every support radius.
// gradW(x) = x*g(q); storing g instead of a 3-D vector field keeps the table
// tiny enough to remain cache resident.
// SPlisHSPlasH: `typedef PrecomputedKernel<CubicKernel, 10000>
// PrecomputedCubicKernel` (Simulation.h), which is the kernel Simulation::init
// selects by default (ENUM_KERNEL_PRECOMPUTED_CUBIC).  Both implementations
// look the value up as 0.5*(T[pos] + T[pos+1]) without interpolating between
// samples, so the error is proportional to the step size: at 1000 the
// per-neighbour W error is 0.10% of W(0), at 10000 it is 0.010%.  The DFSPH
// density tolerance is 0.01-0.05%, so a 1000-entry table puts the kernel's own
// noise at or above the convergence target and the pressure solve grinds
// against its own discretisation.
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
  if (q == Real{0})
    return Real{0};
  if (q <= Real{0.5})
    return (Real{48} / kPi) * (Real{3} * q - Real{2});
  const Real omq = Real{1} - q;
  return -(Real{48} / kPi) * omq * omq / q;
}

// SPlisHSPlasH SPHKernels.h:CubicKernel2D.  The polynomial is shared with
// the 3-D cubic kernel; only its normalization and derivative scaling differ.
constexpr Real CubicKernel2DGradientShape(Real q) {
  if (q == Real{0})
    return Real{0};
  if (q <= Real{0.5})
    return (Real{240} / (Real{7} * kPi)) * (Real{3} * q - Real{2});
  const Real omq = Real{1} - q;
  return -(Real{240} / (Real{7} * kPi)) * omq * omq / q;
}

template <bool Gradient>
constexpr std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)>
MakeCubicKernelTable() {
  std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)> table{};
  for (unsigned int i = 0; i < kKernelTableResolution; ++i) {
    const Real q =
        static_cast<Real>(i) / static_cast<Real>(kKernelTableResolution - 1u);
    table[i] = Gradient ? CubicKernelGradientShape(q)
                        : (Real{8} / kPi) * CubicKernelShape(q);
  }
  if (Gradient)
    table[kKernelTableResolution] = Real{0};
  return table;
}

inline constexpr auto kCubicWTable = MakeCubicKernelTable<false>();
inline constexpr auto kCubicGTable = MakeCubicKernelTable<true>();

template <bool Gradient>
constexpr std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)>
MakeCubicKernel2DTable() {
  std::array<Real, kKernelTableResolution + (Gradient ? 1u : 0u)> table{};
  for (unsigned int i = 0; i < kKernelTableResolution; ++i) {
    const Real q =
        static_cast<Real>(i) / static_cast<Real>(kKernelTableResolution - 1u);
    table[i] = Gradient ? CubicKernel2DGradientShape(q)
                        : (Real{40} / (Real{7} * kPi)) * CubicKernelShape(q);
  }
  if (Gradient)
    table[kKernelTableResolution] = Real{0};
  return table;
}
inline constexpr auto kCubic2DWTable = MakeCubicKernel2DTable<false>();
inline constexpr auto kCubic2DGTable = MakeCubicKernel2DTable<true>();

inline unsigned int CubicKernelTableIndex(Real q) {
  return std::min<unsigned int>(
      static_cast<unsigned int>(q *
                                static_cast<Real>(kKernelTableResolution - 1u)),
      kKernelTableResolution - 2u);
}

struct CubicKernel {
  static Real W(Real r, Real h, bool sim2d = false) {
    if (r < Real{0} || r > h)
      return Real{0};
    const Real q = r / h;
    const Real inv_h = Real{1} / h;
    const Real factor = sim2d ? inv_h * inv_h : inv_h * inv_h * inv_h;
    return (sim2d ? Real{40} / (Real{7} * kPi) : Real{8} / kPi) *
           CubicKernelShape(q) * factor;
  }

  static void gradW(const Real *dx, Real h, Real *out, bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      out[0] = out[1] = out[2] = Real{0};
      return;
    }
    const Real q = std::sqrt(r2) / h;
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real scale =
        sim2d ? CubicKernel2DGradientShape(q) * inv_h2 * inv_h2
              : CubicKernelGradientShape(q) * inv_h2 * inv_h2 * inv_h;
    out[0] = scale * dx[0];
    out[1] = scale * dx[1];
    out[2] = scale * dx[2];
  }

  // Density assembly needs both values for every fluid neighbour. Computing
  // them together avoids evaluating the same Euclidean norm twice while
  // retaining the analytic kernel required by the differentiable replay.
  static Real WAndGrad(const Real *dx, Real h, Real *grad_out,
                       bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      grad_out[0] = grad_out[1] = grad_out[2] = Real{0};
      return r2 > h * h ? Real{0} : W(Real{0}, h, sim2d);
    }
    const Real q = std::sqrt(r2) / h;
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real w_factor = sim2d ? inv_h2 : inv_h2 * inv_h;
    const Real gradient_scale =
        sim2d ? CubicKernel2DGradientShape(q) * inv_h2 * inv_h2
              : CubicKernelGradientShape(q) * inv_h2 * inv_h2 * inv_h;
    grad_out[0] = gradient_scale * dx[0];
    grad_out[1] = gradient_scale * dx[1];
    grad_out[2] = gradient_scale * dx[2];
    return (sim2d ? Real{40} / (Real{7} * kPi) : Real{8} / kPi) *
           CubicKernelShape(q) * w_factor;
  }

  // gradW(x) = x * g(q); this returns g alone. Callers that cache a
  // per-edge gradient store this scalar and rebuild the vector as g * dx,
  // which is bit-identical to the WAndGrad path above (same expression,
  // same order) at a third of the memory traffic.
  static Real WAndGradScale(const Real *dx, Real h, Real *scale_out,
                            bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      *scale_out = Real{0};
      return r2 > h * h ? Real{0} : W(Real{0}, h, sim2d);
    }
    const Real q = std::sqrt(r2) / h;
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real w_factor = sim2d ? inv_h2 : inv_h2 * inv_h;
    *scale_out = sim2d ? CubicKernel2DGradientShape(q) * inv_h2 * inv_h2
                       : CubicKernelGradientShape(q) * inv_h2 * inv_h2 * inv_h;
    return (sim2d ? Real{40} / (Real{7} * kPi) : Real{8} / kPi) *
           CubicKernelShape(q) * w_factor;
  }
};

struct PrecomputedCubicKernel {
  static Real W(Real r, Real h, bool sim2d = false) {
    if (r < Real{0} || r > h)
      return Real{0};
    const Real q = r / h;
    const unsigned int pos = CubicKernelTableIndex(q);
    const Real inv_h = Real{1} / h;
    const Real factor = sim2d ? inv_h * inv_h : inv_h * inv_h * inv_h;
    const auto &table = sim2d ? kCubic2DWTable : kCubicWTable;
    return Real{0.5} * (table[pos] + table[pos + 1u]) * factor;
  }

  static void gradW(const Real *dx, Real h, Real *out, bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      out[0] = out[1] = out[2] = Real{0};
      return;
    }
    const Real q = std::sqrt(r2) / h;
    const unsigned int pos = CubicKernelTableIndex(q);
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real factor = sim2d ? inv_h2 * inv_h2 : inv_h2 * inv_h2 * inv_h;
    const auto &table = sim2d ? kCubic2DGTable : kCubicGTable;
    const Real g = Real{0.5} * (table[pos] + table[pos + 1u]) * factor;
    out[0] = g * dx[0];
    out[1] = g * dx[1];
    out[2] = g * dx[2];
  }

  // W(r) and gradW(x) share the norm and table index.
  static Real WAndGrad(const Real *dx, Real h, Real *grad_out,
                       bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      grad_out[0] = grad_out[1] = grad_out[2] = Real{0};
      if (r2 > h * h)
        return Real{0};
      return W(Real{0}, h, sim2d);
    }
    const Real q = std::sqrt(r2) / h;
    const unsigned int pos = CubicKernelTableIndex(q);
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real inv_h3 = inv_h2 * inv_h;
    const Real g_factor = sim2d ? inv_h2 * inv_h2 : inv_h3 * inv_h2;
    const auto &g_table = sim2d ? kCubic2DGTable : kCubicGTable;
    const auto &w_table = sim2d ? kCubic2DWTable : kCubicWTable;
    const Real g = Real{0.5} * (g_table[pos] + g_table[pos + 1u]) * g_factor;
    grad_out[0] = g * dx[0];
    grad_out[1] = g * dx[1];
    grad_out[2] = g * dx[2];
    return Real{0.5} * (w_table[pos] + w_table[pos + 1u]) *
           (sim2d ? inv_h2 : inv_h3);
  }

  // See CubicKernel::WAndGradScale.
  static Real WAndGradScale(const Real *dx, Real h, Real *scale_out,
                            bool sim2d = false) {
    const Real r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    if (r2 <= Real{0} || r2 > h * h) {
      *scale_out = Real{0};
      if (r2 > h * h)
        return Real{0};
      return W(Real{0}, h, sim2d);
    }
    const Real q = std::sqrt(r2) / h;
    const unsigned int pos = CubicKernelTableIndex(q);
    const Real inv_h = Real{1} / h;
    const Real inv_h2 = inv_h * inv_h;
    const Real inv_h3 = inv_h2 * inv_h;
    const Real g_factor = sim2d ? inv_h2 * inv_h2 : inv_h3 * inv_h2;
    const auto &g_table = sim2d ? kCubic2DGTable : kCubicGTable;
    const auto &w_table = sim2d ? kCubic2DWTable : kCubicWTable;
    *scale_out = Real{0.5} * (g_table[pos] + g_table[pos + 1u]) * g_factor;
    return Real{0.5} * (w_table[pos] + w_table[pos + 1u]) *
           (sim2d ? inv_h2 : inv_h3);
  }
};

struct SimulationKernel {
  static Real W(Real r, Real h, bool sim2d, KernelMethod method) {
    return method == KernelMethod::PrecomputedCubic
               ? PrecomputedCubicKernel::W(r, h, sim2d)
               : CubicKernel::W(r, h, sim2d);
  }

  static void gradW(const Real *dx, Real h, Real *out, bool sim2d,
                    KernelMethod method) {
    if (method == KernelMethod::PrecomputedCubic)
      PrecomputedCubicKernel::gradW(dx, h, out, sim2d);
    else
      CubicKernel::gradW(dx, h, out, sim2d);
  }

  static Real WAndGrad(const Real *dx, Real h, Real *grad_out, bool sim2d,
                       KernelMethod method) {
    return method == KernelMethod::PrecomputedCubic
               ? PrecomputedCubicKernel::WAndGrad(dx, h, grad_out, sim2d)
               : CubicKernel::WAndGrad(dx, h, grad_out, sim2d);
  }

  static Real WAndGradScale(const Real *dx, Real h, Real *scale_out,
                            bool sim2d, KernelMethod method) {
    return method == KernelMethod::PrecomputedCubic
               ? PrecomputedCubicKernel::WAndGradScale(dx, h, scale_out, sim2d)
               : CubicKernel::WAndGradScale(dx, h, scale_out, sim2d);
  }
};

inline void displacement(const Real *x, int64_t i, int64_t j, Real *dx) {
  dx[0] = x[3 * i + 0] - x[3 * j + 0];
  dx[1] = x[3 * i + 1] - x[3 * j + 1];
  dx[2] = x[3 * i + 2] - x[3 * j + 2];
}

// Shared by the Weiler2018 viscosity solver's diagonal preconditioner blocks
// and by the RKPM gradient-correction matrix (_gradient_correction.h): both
// need a plain 3x3 inverse with no external dependency inside the
// Enzyme-differentiated translation unit.
inline bool invert3x3(const Real *matrix, Real *inverse) {
  const Real determinant =
      matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
      matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
      matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
  if (determinant == Real{0})
    return false;
  const Real scale = Real{1} / determinant;
  inverse[0] = (matrix[4] * matrix[8] - matrix[5] * matrix[7]) * scale;
  inverse[1] = (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * scale;
  inverse[2] = (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * scale;
  inverse[3] = (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * scale;
  inverse[4] = (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * scale;
  inverse[5] = (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * scale;
  inverse[6] = (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * scale;
  inverse[7] = (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * scale;
  inverse[8] = (matrix[0] * matrix[4] - matrix[1] * matrix[3]) * scale;
  return true;
}

} // namespace hagelslag
