#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// The viscosity of Weiler et al. (2018), exact for linear flow. Used by the
// divergence_free scheme.
//
// Weiler's pair force acts along the line of centres, on the rate b at which
// two elements approach each other:
//
//   b_ij = r_ij . (v_i - v_j),   r_ij = (x_i - x_j) / |x_i - x_j|,
//   a_i  = -2 (d + 2) nu sum_j V_j w_ij b_ij r_ij,   w = |W'(r)| / r.
//
// It derives from the dissipation sum_i V_i nu (d + 2) sum_j V_j w_ij b_ij^2,
// which needs the fourth moment sum_j V_j w x^2 r r r r of the arrangement to be
// that of the continuum. With the 12 neighbours of h = 2 d it is not: on a
// square lattice the viscosity is 0.66 nu for shear along the axes and 1.36 nu
// along the diagonals, and disorder scatters it by 16 %.
//
// So the linear part of the motion is taken out of the pair force and given its
// exact dissipation. With D the strain rate from the gradient that the pressure
// projection uses (_linear_gradient.h) the dissipation is 2 nu E,
//
//   E = sum_i U_i D_i : D_i
//       + (d + 2) / 2 sum_i V_i sum_j V_j w_ij (b_ij - x_ij r_ij . D_i r_ij)^2.
//
// Properties that hold for any arrangement and however far the solver iterates:
//   - E is a sum of squares, so viscosity cannot feed a motion;
//   - it depends on the strain rate only: rigid motion feels no friction,
//     linear and angular momentum are conserved, and a free surface carries the
//     stress nu (grad v + grad v^T) and needs no treatment;
//   - a linear flow has D_i = D and b = x r . D r, so it dissipates 2 nu D : D.
//     Only elements with too few neighbours for a gradient, in filaments and
//     drops, have D_i = 0 and Weiler's original force.
// Between walls, where the face areas close, a uniform stress exerts no net
// force, so plane shear flow is in exact equilibrium.
//
// A flat no-slip wall is a half space of fluid whose velocity continues the
// linear profile between element and wall. Its share of the second sum is an
// integral over the kernel, tabulated against the wall distance. A free-slip
// wall only resists normal motion. boundary_viscosity / viscosity goes from one
// to the other.
class CorrectedWeiler final {
public:
  // `velocity_change` is the change in the last step, the first guess, and
  // receives the new one. Adds the viscous acceleration, implicit in time with
  // the other `accelerations` included. Returns the number of iterations.
  std::int64_t apply(const FluidModelView &fluid,
                     const SimulationParameters &parameters, Real dt,
                     Real *accelerations, Real *velocity_change);
  std::int64_t allocatedRealCount() const {
    return static_cast<std::int64_t>(
        predicted_.size() + residual_.size() + preconditioned_.size() +
        direction_.size() + product_.size() + pair_.size() + inverse_volume_.size() + moment_.size() +
        strain_.size() + stress_.size() + diagonal_.size());
  }

private:
  template <int Dimension, bool Enclosed>
  std::int64_t solve(const FluidModelView &fluid,
                     const SimulationParameters &parameters, Real dt,
                     Real *accelerations, Real *velocity_change);

  std::vector<Real> predicted_, residual_, preconditioned_, direction_, product_;
  std::vector<Real> pair_;   // V_j w / x^2 per edge
  std::vector<Real> inverse_volume_; // 1 / U, 0 without a gradient
  std::vector<Real> moment_; // sum_j V_j w x^2 r r r r
  std::vector<Real> strain_; // -(d + 2) D
  std::vector<Real> stress_; // dE/dD L / U
  std::vector<Real> diagonal_; // inverse blocks, xx yy zz xy xz yz
};

} // namespace hagelslag
