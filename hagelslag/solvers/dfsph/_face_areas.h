#pragma once

// Virtual face areas between particles, after Chiu, Wang, Hu & Jameson (2012)
// and Trask, Bochev & Perego (2020).
//
// Every fluid edge gets an area vector A_ij = -A_ji and every wall face an area
// a_f, such that Gauss's theorem holds exactly for linear fields around every
// particle:
//
//   sum_j A_ij - sum_f a_f n_f                              = 0     (closed)
//   sum_j A_ij (x_j - x_i)^T / 2 + sum_f a_f s_f n_f n_f^T  = U_i 1
//
// with s_f the distance to the wall. The enclosed volume U_i is whatever the
// geometry gives, close to V_i. Prescribing it would be wrong: where particles
// are a little denser, a patch of them encloses less than the sum of its V_i.
// The divergence of a linear field is then exact up to the factor U_i / V_i, and
// zero whenever it should be.
//
// Among all such areas we take those closest to the plain SPH areas
// 2 V_i V_j grad W_ij (and 2 V_i |grad lambda| at walls), in the norm
// sum |dA_ij|^2 / w_ij with the weights of the SPH Laplacian,
// w_ij = -V_i V_j W'(r) / r. They are
//   A_ij = w_ij [l_i - l_j + (M_i + M_j) (x_j - x_i) / 2]
// with Lagrange multipliers l (a vector) and M (a matrix) per particle, which
// solve a symmetric positive semidefinite system.
//
// The conditions need a volume without gaps: a fluid enclosed by walls.

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/dfsph/_reorder.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

class FaceAreas final {
public:
  // `edge_scale` is V_j W'(r) / r per fluid edge.
  void update(const FluidModelView &fluid, const Real *edge_scale);

  // Call after the particles were reordered: the multipliers of the previous
  // step start the next solve.
  void reorder(const std::vector<int> &new_to_old) {
    hagelslag::reorder(multipliers_, new_to_old);
  }

  const Real *edges() const { return edge_areas_.data(); } // [edges, 3]
  const Real *walls() const { return wall_areas_.data(); } // [wall faces]
  // [n, 3] sum_f a_f n_f - sum_j A_ij / 2, the factor of v_i in D v.
  const Real *own() const { return own_.data(); }
  std::int64_t iterations() const { return iterations_; }

private:
  template <int Dimension>
  void solve(const FluidModelView &fluid, const Real *edge_scale);

  std::vector<Real> edge_areas_, wall_areas_, own_;
  std::vector<Real> multipliers_, residual_, preconditioned_, direction_;
  std::vector<Real> product_, inverse_blocks_;
  std::int64_t iterations_ = 0;
};

} // namespace hagelslag
