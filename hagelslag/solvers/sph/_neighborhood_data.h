#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Contiguous topology owned by NeighborhoodSearch plus kernel gradients owned
// by Simulation's shared SPH state and refreshed after each search.
struct NeighborhoodData {
  const std::int64_t *fluid_neighbor_offsets = nullptr;
  const unsigned int *fluid_neighbor_indices = nullptr;
  const Real *fluid_volume_gradient = nullptr;
  // V_j * g(q) for the same fluid edges, where gradW(x) = x * g(q). One double
  // per edge instead of three, with the vector rebuilt as scale * dx from the
  // displacement every consumer already forms. The 3-vector cache above is
  // 24 B/edge and is re-streamed by every solver sweep -- 34 MB per sweep at
  // 50k particles -- which measurably saturates before the cores do: an
  // isolated replica of the projection loop scales 1.32x over 8 threads on the
  // 3-vector form against 3.63x on this one. Null when the RKPM gradient
  // correction is enabled, whose corrected gradient is a matrix product and so
  // is not parallel to dx; consumers fall back to the 3-vector cache then.
  const Real *fluid_volume_gradient_scale = nullptr;
  const std::int64_t *boundary_neighbor_offsets = nullptr;
  const unsigned int *boundary_neighbor_indices = nullptr;
  // V_b * grad W for every boundary contact, built once per step alongside the
  // fluid gradients. The pressure and divergence solves walk these contacts on
  // every Jacobi iteration; recomputing grad W there costs a square root and a
  // polynomial per contact per iteration for a value that cannot change while
  // the solve runs. SPlisHSPlasH recomputes it too, but its gradW is a table
  // lookup rather than an analytic evaluation.
  //
  // Layout matches boundary_neighbor_offsets for particle samples, and is
  // [body, particle] for a volume map, mirroring the boundary volume buffers.
  const Real *boundary_volume_gradient = nullptr;
  // The same contacts under the RKPM shape function of Eq. (31), i.e.
  // grad Phi_k(x_i) in place of V_k grad W_ik. Null unless the gradient
  // correction is enabled.
  //
  // This is deliberately a second buffer rather than a rewrite of the one
  // above. Sec. 5.1 corrects exactly one term, the boundary pressure force of
  // Eq. (32) -> Eq. (34); it does not correct the density. DFSPH's factor and
  // its density-change predictor sum this same cache to estimate D rho / Dt,
  // and that estimate is only meaningful while it is the time derivative of
  // the density the density pass actually measures -- which is the plain
  // kernel sum. Feed the corrected gradient into the predictor and the solve
  // converges (p_iter stays at 2) against a quantity that is no longer the
  // real density error, so the true density walks off unchecked: on a grid
  // sliding down an irregularly sampled plane it reaches 1137 kg/m^3 and
  // ejects particles off the boundary at 8 m/s.
  const Real *boundary_volume_gradient_corrected = nullptr;
  std::int64_t particle_count = 0;
};

struct MutableNeighborhoodData {
  Real *fluid_volume_gradient = nullptr;
  Real *fluid_volume_gradient_scale = nullptr;
  Real *boundary_volume_gradient = nullptr;
  Real *boundary_volume_gradient_corrected = nullptr;
};

} // namespace hagelslag
