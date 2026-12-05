#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Generalized wall boundary condition of Adami, Hu & Adams (2012), "A
// generalized wall boundary condition for smoothed particle hydrodynamics",
// J. Comput. Phys. 231:7057-7075.
//
// A wall sample b carries, for the viscous stencil only, the mirrored velocity
//
//     v_b = 2 v_wall(b) - vtilde_b,   vtilde_b = sum_f v_f W_bf / sum_f W_bf
//
// where the sums run over fluid neighbours of b. The Shepard-interpolated
// velocity halfway between b and an adjacent fluid particle is then v_wall to
// first order, whatever the kernel truncation at the wall, so the viscous
// stencil sees the true wall shear. This is what holds no-slip, and it has no
// free parameter: the wall couples with the fluid viscosity nu, not with a
// separate tuned nu_b.
//
// SPlisHSPlasH has no equivalent -- its boundary samples carry the rigid-body
// velocity and the only tangential coupling is the `viscosityBoundary` knob,
// which defaults to zero (i.e. free-slip walls). That is adequate for the
// free-surface scenes it ships and cannot hold a driven-wall benchmark.
//
// The mirrored velocity is a device for the velocity gradient, not a material
// velocity: the continuity, divergence and pressure stencils must keep the
// true wall velocity, or the mirror injects spurious mass flux.
// Serial form of the same mirror for the differentiable replay path, which
// re-executes a step with no threading and no allocation so the adjoint can be
// taken through it. `weights` is scratch of length sample_count; `out` is
// 3*sample_count. Replay must apply exactly the wall the forward step applied,
// or the recorded gradient is a gradient of a different simulation.
// Integer scratch: `row_offsets` of length sample_count+1, `cursors` of
// length sample_count, `fluid_indices` of length (fluid->boundary edge count).
// `out` is 3*sample_count.
void computeNoSlipBoundaryVelocitiesReplay(const FluidModelView &fluid,
                                           const Real *wall_velocities,
                                           std::int64_t sample_count,
                                           std::int64_t *row_offsets,
                                           std::int64_t *cursors,
                                           std::int32_t *fluid_indices,
                                           Real *out);

class BoundaryNoSlipVelocities {
public:
  // Recomputes the mirrored velocities from the current fluid state. Requires
  // a particle-sample boundary with a current neighbour search;
  // `wall_velocities` are the true (rigid-body) sample velocities. No-op for
  // any other boundary representation.
  void update(const FluidModelView &fluid, const Real *wall_velocities,
              std::int64_t sample_count);

  // Null until the first successful update.
  const Real *velocities() const {
    return velocities_.empty() ? nullptr : velocities_.data();
  }

private:
  void buildTranspose(const FluidModelView &fluid, std::int64_t sample_count);

  std::vector<Real> velocities_;
  // Boundary-sample -> fluid-particle adjacency, transposed each step from the
  // fluid -> boundary lists the neighbour search produces. Transposing costs
  // two O(edges) passes and keeps the sum a gather, which is both threadable
  // without atomics and consistent with how every other kernel here walks
  // neighbours.
  std::vector<std::int64_t> row_offsets_;
  std::vector<std::int32_t> fluid_indices_;
};

} // namespace hagelslag
