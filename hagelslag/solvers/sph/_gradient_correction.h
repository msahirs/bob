#pragma once

// Linearized RKPM gradient correction (Westhofen, Jeske & Bender, "A
// comparison of linear consistent correction methods for first-order SPH
// derivatives", SCA 2023, Sec. 4.2.3, Eq. 29-31). Opt-in: only computed when
// SimulationParameters::gradient_correction_enabled is set, and only consumed
// by the non-pressure force modules (viscosity, vorticity, and the boundary
// contacts they read) -- never by the DFSPH pressure/divergence solve, which
// depends on the plain kernel gradient's antisymmetry (gradW_ij = -gradW_ji)
// for its Jacobi iteration and momentum conservation.
//
// Per particle i, the correction matrix is
//   J_i = [ sum_j V_j * W_ij * x_ij (x) x_ij ]^-1                  (Eq. 30)
// and the corrected shape-function gradient is
//   gradPhi_j(x_i) = -J_i * (m_j/rho_j) * x_ij * W_ij              (Eq. 31)
// where x_ij = x_i - x_j and V_j = m_j/rho_j is the standard SPH volume.
// The sum in Eq. 30 runs over fluid AND boundary neighbours (Sec. 5.1),
// since the boundary sampling is what the correction exists to fix.
//
// The critical asymmetry that makes this different from plain gradW_ij:
// gradPhi_j(x_i) uses J_i (the matrix of the particle the derivative is
// AT), never J_j. The paper's shape-function notation Phi_j(x_i) always
// means "shape function contributed by neighbour j, evaluated at x_i", and
// Eq. 18/31 show the correction matrix is always the one belonging to the
// evaluation point x_i, not the neighbour. Because J_i != J_j in general,
// gradPhi_j(x_i) != -gradPhi_i(x_j): the correction breaks the plain
// kernel's antisymmetry, which is exactly why every application in the
// paper (Eq. 38, 39, 47) spells out which one-sided term it needs, or
// combines both explicitly for the symmetric (momentum-conserving) form
// (Eq. 16, used by Eq. 38's div(E)). This header mirrors that: it exposes
// one-sided gradients evaluated at either particle, and callers combine
// them exactly the way their specific paper equation does -- there is no
// single generic "symmetric gradient" that fits every site.

#include <cstdint>

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {

// Number of Reals per particle in the correction buffer: two row-major 3x3
// matrices, see kCorrectionSph / kCorrectionRest below.
inline constexpr std::int64_t kCorrectionMatrixStride = 18;
// Offset of the matrix built with the SPH volume m_j/rho_j -- Eq. 30 as
// written, for operators that sum with that weight (Takahashi2015, vorticity).
inline constexpr std::int64_t kCorrectionSph = 0;
inline constexpr std::int64_t kCorrectionRest = 9;
// Offset of the matrix built with the rest volume m_j/rho0, for operators that
// sum with the particle mass instead (Bender2017's strain rate).
//
// The distinction is not cosmetic. For a linear field the corrected gradient
// gives grad v_i = Omega * M * J_i^T, so it collapses to the exact Omega only
// when J_i inverts the *same* weighted matrix M the operator itself sums with.
// A constant factor between the two is harmless (it scales Omega, which stays
// antisymmetric), but m_j/rho_j and m_j differ by rho_j, which varies -- and
// varies most at the free surface, which is exactly where the correction is
// supposed to work. Using one matrix for both leaves a ~3% residual ghost
// force on a rigid rotation instead of zero.

// Computes both correction matrices per active particle into
// `correction_matrices` (kCorrectionMatrixStride Reals per particle, caller
// sized to kCorrectionMatrixStride * fluid.capacity). Requires
// fluid.neighborhood and boundary contacts to already be current (call after
// computeDensitiesAndNeighborhoodData).
void computeGradientCorrectionMatrices(const FluidModelView &fluid,
                                       Real *correction_matrices);
void computeGradientCorrectionMatricesReplay(const FluidModelView &fluid,
                                             Real *correction_matrices);

// Rewrites the cached V_k * gradW_ik for every boundary contact with the
// corrected V_k * gradPhi_k(x_i) (Sec. 5.1, Eq. 32 -> Eq. 34).
//
// Applied to the cache rather than at each use so that the boundary pressure
// force, the pressure operator that solves for it, the DFSPH factor and the
// density change all see the same gradient -- correcting only the force would
// leave the solve inconsistent with the force it is solving for.
//
// Only the boundary term is corrected. The fluid-fluid pressure gradient keeps
// the plain kernel, whose exact antisymmetry gradW_ij = -gradW_ji is what makes
// the pressure force conserve momentum; boundary samples are static and carry
// no reaction pair, so correcting them does not disturb that.
void correctBoundaryVolumeGradients(const FluidModelView &fluid,
                                    const Real *correction_matrices,
                                    Real *boundary_volume_gradient);

// gradPhi_j(x_i) = -J_i * x_ij * W_ij, without the volume factor (Eq. 31
// divided by V_j / m_j*rho_j as needed by the caller). `disp` is x_i - x_j,
// `matrix` is J_i (the 9-Real row-major matrix belonging to the particle at
// the evaluation point, i.e. the first subscript's position).
// Matrix of `particle` for the given weighting; `matrices` is the buffer.
inline const Real *correctionMatrix(const Real *matrices, std::int64_t particle,
                                    std::int64_t which) {
  return matrices + kCorrectionMatrixStride * particle + which;
}

inline void correctedShapeGradient(const Real *matrix, const Real *disp,
                                   Real kernel_value, Real *out) {
  const Real scale = -kernel_value;
  out[0] = scale * (matrix[0] * disp[0] + matrix[1] * disp[1] +
                    matrix[2] * disp[2]);
  out[1] = scale * (matrix[3] * disp[0] + matrix[4] * disp[1] +
                    matrix[5] * disp[2]);
  out[2] = scale * (matrix[6] * disp[0] + matrix[7] * disp[1] +
                    matrix[8] * disp[2]);
}

// V_j * gradPhi_j(x_i) (Eq. 31 with its volume factor), the direct corrected
// replacement for fluid_volume_gradient's V_j * gradW_ij. Uses J_i only.
inline void correctedVolumeGradientAtI(const Real *J_i, const Real *disp,
                                       Real kernel_value, Real neighbor_volume,
                                       Real *out) {
  correctedShapeGradient(J_i, disp, kernel_value, out);
  out[0] *= neighbor_volume;
  out[1] *= neighbor_volume;
  out[2] *= neighbor_volume;
}

} // namespace hagelslag
