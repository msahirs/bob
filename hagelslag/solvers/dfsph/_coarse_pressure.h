#pragma once

// Coarse level of the pressure solve with a free surface. Between walls the
// hydrostatic pressure is taken out beforehand and a solve starts close to its
// solution, so nothing there has to travel far.
//
// One iteration of conjugate gradients carries pressure across one kernel, so
// deep water needs many of them: their number grows with the resolution. Here
// the pressure is also expanded in piecewise multilinear functions phi_a on a
// grid of a few kernels, whose small matrix A_ab = (D^T phi_a, D^T phi_b) is
// factorised. Added to the diagonal preconditioner, z = r + phi A^-1 phi^T r,
// it carries pressure across the whole fluid at once. The hydrostatic pressure
// is linear and therefore part of this space.
//
// This is a preconditioner: it changes the path to the solution, not the
// solution, and nothing in the conservation laws depends on it. The functions
// move with the elements, so the matrix changes slowly and is kept until a solve
// needs more iterations than the first one with it. Not longer, although that
// would be faster: the solver measures its error with this matrix, and stops too
// early with an old one.
//
// Elements on their bound take no part. Leaving them out of phi on both sides
// keeps the preconditioner symmetric and positive definite on the free set of
// the bound-constrained solver, whatever that set is.

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/dfsph/_corrected_projection.h"
#include "hagelslag/solvers/dfsph/_reorder.h"

namespace hagelslag {

class CoarsePressure final {
public:
  // Call after the elements were reordered.
  void reorder(const std::vector<int> &new_to_old) {
    hagelslag::reorder(cell_, new_to_old);
    hagelslag::reorder(weight_, new_to_old);
  }
  bool outdated(const FluidModelView &fluid) const {
    return outdated_ ||
           cell_.size() != static_cast<std::size_t>(fluid.active_count);
  }
  // Call after every solve. The first one starts without a pressure, so its
  // iterations are no measure for the others.
  void report(std::int64_t iterations) {
    if (!started_) {
      started_ = true;
      return;
    }
    if (first_iterations_ < 0)
      first_iterations_ = iterations;
    outdated_ = iterations > first_iterations_;
  }
  // The functions span the elements with `member` set.
  void update(const FluidModelView &fluid,
              const CorrectedProjection::Operator &matrix,
              const std::uint8_t *member);
  // out += phi A^-1 phi^T V r on the elements with `free` set, in
  // variables scaled by S = diag(M)^-1/2.
  void add(const FluidModelView &fluid, const Real *scale,
           const std::uint8_t *free, const Real *residual, Real *out);

private:
  template <int Dimension>
  void assemble(const FluidModelView &fluid,
                const CorrectedProjection::Operator &matrix,
                const std::uint8_t *member);
  void factorise();

  bool outdated_ = true;
  bool started_ = false;
  std::int64_t first_iterations_ = -1; // of the first counted solve with it
  int corners_ = 4;
  std::int64_t size_ = 0;
  std::vector<std::int32_t> cell_; // [n], -1: takes no part
  std::vector<Real> weight_;       // [n, corners]
  std::vector<std::int32_t> node_; // [cells, corners]
  // Symmetric matrix by rows from the first nonzero to the diagonal.
  std::vector<std::int64_t> first_, row_;
  std::vector<double> matrix_, value_;
};

} // namespace hagelslag
