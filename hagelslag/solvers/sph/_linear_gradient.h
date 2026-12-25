#pragma once

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Symmetric 3x3 stored as xx yy zz xy xz yz.
inline void multiplySymmetric(const Real *m, const Real *x, Real *out) {
  out[0] = m[0] * x[0] + m[3] * x[1] + m[4] * x[2];
  out[1] = m[3] * x[0] + m[1] * x[1] + m[5] * x[2];
  out[2] = m[4] * x[0] + m[5] * x[1] + m[2] * x[2];
}

// The velocity gradient whose trace the pressure projection sets to zero, for
// forces that have to be consistent with it. It is exact for linear fields:
//
//   (grad v)_i = [ sum_j (v_j - v_i) (x) g_ij
//                  + sum_f s_f (v_i - v_wall) (x) n_f ] L_i / U_i,  g_ij = -g_ji
//
// Between walls the g_ij are half the face areas and L = 1. With a free surface
// g_ij = V_i V_j grad W_ij, U = V, and L is the kernel correction.
struct LinearGradient {
  const Real *edge_area = nullptr; // [edges, 3] 2 g_ij, or null: the kernel's
  const Real *wall_area = nullptr; // [wall faces] s_f, or null: 2 V_i flux
  const Real *correction = nullptr; // [n, 6] L, xx yy zz xy xz yz, or null: 1
};

} // namespace hagelslag
