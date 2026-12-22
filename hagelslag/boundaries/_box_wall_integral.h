#pragma once

// Density contribution of a box-shaped wall.
//
// A fluid particle next to a wall is missing the neighbours that would have
// been where the solid is, so the wall has to contribute
//
//     rho = sum over fluid + rho0 lambda(x)
//
// with lambda the share of the kernel that falls in the solid, evaluated the way
// the fluid side is: as a particle sum. lambda is what a continuation of the
// particle lattice into the solid would contribute, averaged over where that
// lattice sits along the wall (so a flat wall has no artificial roughness).
// A particle resting half a spacing from a face, edge or corner then has the
// same density as one in the interior, with no volume or density factor and no
// wall particles.
//
// For axis-aligned faces this is a combination of one dimensionless function of
// the plane offsets in units of the support radius, Q(a, b, c): the sum over
// the region beyond the planes y1 = a, y2 = b, y3 = c. Q is tabulated once.
//
// The rest of the solver addresses a wall as one contact point with a volume,
// so the contact is chosen to reproduce both the density and its gradient:
// a distance r along grad(lambda) and a volume V with
//
//     V W(r) = lambda,   V |W'(r)| = |grad lambda|.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "hagelslag/solvers/sph/_real.h"

namespace hagelslag {

inline constexpr int kWallTableIntervals = 64;
inline constexpr int kWallTableNodes = kWallTableIntervals + 1;

// Cubic B-spline coefficients of Q. Filled by buildBoxWallTables(); read-only
// afterwards.
extern Real g_wall_table_3d[kWallTableNodes * kWallTableNodes * kWallTableNodes];
extern Real g_wall_table_2d[kWallTableNodes * kWallTableNodes];

// Idempotent and thread safe. Call before the first evaluation.
void buildBoxWallTables();

// State of one face of a container. The solid lies beyond the closed faces. By
// default it extends indefinitely sideways past an open face, which is right
// for the rim of an open tank. If another body continues the wall there (a
// moving lid between fixed side walls), kFaceShared ends the solid at that
// plane, so the bodies together cover the outside exactly once.
inline constexpr std::int32_t kFaceOpen = 0;
inline constexpr std::int32_t kFaceClosed = 1;
inline constexpr std::int32_t kFaceShared = 2;

namespace wall_detail {

// Cubic B-spline weights and their derivatives at t in [0, 1]. The spline is
// C2, so the wall gradient stays continuously differentiable for the adjoint.
inline void cubicWeights(Real t, Real *value, Real *slope) {
  const Real t2 = t * t, t3 = t2 * t, rest = Real{1} - t;
  constexpr Real sixth = Real{1} / Real{6};
  value[0] = sixth * rest * rest * rest;
  value[1] = sixth * (Real{3} * t3 - Real{6} * t2 + Real{4});
  value[2] = sixth * (Real{-3} * t3 + Real{3} * t2 + Real{3} * t + Real{1});
  value[3] = sixth * t3;
  slope[0] = Real{-0.5} * rest * rest;
  slope[1] = Real{0.5} * (Real{3} * t2 - Real{4} * t);
  slope[2] = Real{0.5} * (Real{-3} * t2 + Real{2} * t + Real{1});
  slope[3] = Real{0.5} * t2;
}

struct AxisStencil {
  int node[4];
  Real value[4];
  Real slope[4];
};

inline AxisStencil axisStencil(Real a) {
  constexpr Real per_unit = Real{kWallTableIntervals} / Real{2};
  const Real position = (a + Real{1}) * per_unit;
  const int cell = std::min(std::max(static_cast<int>(position), 0),
                            kWallTableIntervals - 1);
  AxisStencil stencil;
  cubicWeights(position - static_cast<Real>(cell), stencil.value,
               stencil.slope);
  for (int k = 0; k < 4; ++k) {
    // Q is flat at both ends, so the coefficients mirror there.
    const int node = std::abs(cell + k - 1);
    stencil.node[k] = node > kWallTableIntervals
                          ? 2 * kWallTableIntervals - node
                          : node;
    stencil.slope[k] *= per_unit;
  }
  return stencil;
}

inline void corner3d(const Real *a, Real &q, Real *dq) {
  const AxisStencil x = axisStencil(a[0]), y = axisStencil(a[1]),
                    z = axisStencil(a[2]);
  q = dq[0] = dq[1] = dq[2] = Real{0};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      Real section = Real{0}, section_slope = Real{0};
      for (int k = 0; k < 4; ++k) {
        const Real sample =
            g_wall_table_3d[x.node[i] +
                            kWallTableNodes *
                                (y.node[j] + kWallTableNodes * z.node[k])];
        section += z.value[k] * sample;
        section_slope += z.slope[k] * sample;
      }
      q += x.value[i] * y.value[j] * section;
      dq[0] += x.slope[i] * y.value[j] * section;
      dq[1] += x.value[i] * y.slope[j] * section;
      dq[2] += x.value[i] * y.value[j] * section_slope;
    }
  }
}

inline void corner2d(const Real *a, Real &q, Real *dq) {
  const AxisStencil x = axisStencil(a[0]), y = axisStencil(a[1]);
  q = dq[0] = dq[1] = dq[2] = Real{0};
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      const Real sample =
          g_wall_table_2d[x.node[i] + kWallTableNodes * y.node[j]];
      q += x.value[i] * y.value[j] * sample;
      dq[0] += x.slope[i] * y.value[j] * sample;
      dq[1] += x.value[i] * y.slope[j] * sample;
    }
  }
}

// Sum over the region low < y < high (planes relative to the particle, in units
// of h, within [-1, 1]) by inclusion-exclusion. `slope` is its derivative with
// respect to a common shift of both planes of an axis.
inline void regionSum(const Real *low, const Real *high, bool simulation_2d,
                      Real &sum, Real *slope) {
  const int dimension = simulation_2d ? 2 : 3;
  // Locals, written out once: Enzyme cannot type a memset of the outputs.
  Real total = Real{0};
  Real sx = Real{0}, sy = Real{0}, sz = Real{0};
  for (int corner = 0; corner < (1 << dimension); ++corner) {
    Real a[3] = {Real{0}, Real{0}, Real{0}};
    Real sign = Real{1};
    bool vanishes = false;
    for (int axis = 0; axis < dimension; ++axis) {
      const bool upper = (corner >> axis) & 1;
      a[axis] = upper ? high[axis] : low[axis];
      if (upper) {
        sign = -sign;
        vanishes = vanishes || a[axis] >= Real{1};
      }
    }
    if (vanishes)
      continue;
    Real q, dq[3];
    if (simulation_2d)
      corner2d(a, q, dq);
    else
      corner3d(a, q, dq);
    total += sign * q;
    sx += sign * dq[0];
    sy += sign * dq[1];
    sz += sign * dq[2];
  }
  sum = total;
  slope[0] = sx;
  slope[1] = sy;
  slope[2] = sz;
}

} // namespace wall_detail

// lambda and its gradient at a point given in the box's local frame.
//
// A container (solid_inside == false) is solid beyond each closed face; a rigid
// box (solid_inside == true) is solid between its faces.
inline void boxWallIntegral(const Real *x, const Real *box_min,
                            const Real *box_max, Real thickness,
                            bool solid_inside, const std::int32_t *faces,
                            bool simulation_2d, Real support_radius,
                            Real &lambda, Real *gradient) {
  const int dimension = simulation_2d ? 2 : 3;
  const Real inverse_h = Real{1} / support_radius;
  // Per axis, the offsets of the two face planes from x in units of h. An open
  // face is infinitely far away.
  Real low[3], high[3], outer_low[3], outer_high[3];
  bool shared = false;
  for (int axis = 0; axis < dimension; ++axis) {
    const std::int32_t low_face = faces[2 * axis];
    const std::int32_t high_face = faces[2 * axis + 1];
    const Real lower = std::min(
        std::max((box_min[axis] + thickness - x[axis]) * inverse_h, Real{-1}),
        Real{1});
    const Real upper = std::min(
        std::max((box_max[axis] - thickness - x[axis]) * inverse_h, Real{-1}),
        Real{1});
    low[axis] = low_face != kFaceOpen ? lower : Real{-1};
    high[axis] = high_face != kFaceOpen ? upper : Real{1};
    outer_low[axis] = low_face == kFaceShared ? lower : Real{-1};
    outer_high[axis] = high_face == kFaceShared ? upper : Real{1};
    shared = shared || low_face == kFaceShared || high_face == kFaceShared;
  }
  Real inside, slope[3];
  wall_detail::regionSum(low, high, simulation_2d, inside, slope);
  gradient[2] = Real{0};
  // Every plane offset changes by -1/h per unit of x.
  if (solid_inside) {
    lambda = inside;
    for (int axis = 0; axis < dimension; ++axis)
      gradient[axis] = -inverse_h * slope[axis];
    return;
  }
  // The whole support is 1.
  Real outer = Real{1}, outer_slope[3] = {Real{0}, Real{0}, Real{0}};
  if (shared)
    wall_detail::regionSum(outer_low, outer_high, simulation_2d, outer,
                           outer_slope);
  lambda = outer - inside;
  for (int axis = 0; axis < dimension; ++axis)
    gradient[axis] = inverse_h * (slope[axis] - outer_slope[axis]);
}

// q in [0, 1) with -s'(q) / s(q) == ratio for the cubic spline shape s; the
// left side rises monotonically from 0 to infinity.
inline Real cubicDistanceForRatio(Real ratio) {
  if (ratio >= Real{6})
    return Real{1} - Real{3} / ratio;
  Real q = std::min(ratio / Real{12}, Real{0.5});
  for (int iteration = 0; iteration < 8; ++iteration) {
    const Real f = q * (Real{12} - Real{18} * q) -
                   ratio * (q * q * (Real{6} * q - Real{6}) + Real{1});
    const Real slope = Real{12} - Real{36} * q -
                       ratio * q * (Real{18} * q - Real{12});
    q = std::min(std::max(q - f / slope, Real{0}), Real{0.5});
  }
  return q;
}

} // namespace hagelslag
