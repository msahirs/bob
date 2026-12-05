#include "hagelslag/solvers/sph/_gradient_correction.h"

#include <cmath>
#include <cstring>

#include <omp.h>

#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

// Eq. 30: J_i = [ sum_j V_j * W_ij * x_ij (x) x_ij ]^-1, summed over fluid
// and boundary neighbours alike (Sec. 5.1 folds the boundary sampling into
// the same correction). Falls back to the identity (leaving that particle's
// gradient uncorrected) when the accumulated matrix is singular or
// near-singular -- an isolated particle or a planar/collinear neighbourhood,
// exactly the case the paper's SVD-threshold fallback (Sec. 4.2.1) also
// leaves uncorrected. A direct 3x3 inverse with a determinant guard is the
// right amount of robustness here: the matrix is always symmetric PSD by
// construction (a sum of w_ij * outer(x_ij, x_ij) with w_ij >= 0), so it is
// singular only when the neighbourhood truly does not span 3 (or, in 2-D, 2)
// independent directions -- there is no ill-conditioned-but-technically-
// invertible regime an SVD would catch that a determinant threshold misses
// for a matrix this well-behaved.
void computeGradientCorrectionMatrixForParticle(const FluidModelView &fluid,
                                                std::int64_t particle,
                                                Real *matrix_out) {
  Real accumulated[9] = {};
  Real accumulated_rest[9] = {};
  if (!fluid.active[particle]) {
    for (std::int64_t entry = 0; entry < kCorrectionMatrixStride; ++entry)
      matrix_out[entry] = Real{0};
    matrix_out[kCorrectionSph + 0] = matrix_out[kCorrectionSph + 4] =
        matrix_out[kCorrectionSph + 8] = Real{1};
    matrix_out[kCorrectionRest + 0] = matrix_out[kCorrectionRest + 4] =
        matrix_out[kCorrectionRest + 8] = Real{1};
    return;
  }
  const auto accumulateInto = [](Real *target, const Real *disp, Real weight) {
    target[0] += weight * disp[0] * disp[0];
    target[1] += weight * disp[0] * disp[1];
    target[2] += weight * disp[0] * disp[2];
    target[3] += weight * disp[1] * disp[0];
    target[4] += weight * disp[1] * disp[1];
    target[5] += weight * disp[1] * disp[2];
    target[6] += weight * disp[2] * disp[0];
    target[7] += weight * disp[2] * disp[1];
    target[8] += weight * disp[2] * disp[2];
  };
  const auto accumulateOuter = [&](const Real *disp, Real sph_weight,
                                   Real rest_weight) {
    accumulateInto(accumulated, disp, sph_weight);
    accumulateInto(accumulated_rest, disp, rest_weight);
  };

  const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge) {
    const std::int64_t neighbor =
        static_cast<std::int64_t>(fluid.neighborhood.fluid_neighbor_indices[edge]);
    if (!fluid.active[neighbor])
      continue;
    Real disp[3];
    displacement(fluid.positions, particle, neighbor, disp);
    const Real w = SimulationKernel::W(
        std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]),
        fluid.support_radius, fluid.sim2d, fluid.kernel_method);
    // Eq. 30 weights this with the SPH volume m_j/rho_j, which is also the
    // weight the corrected gradient sums with. That agreement is what makes
    // the correction exact: for a linear field, grad v_i = Omega * M * J_i^T,
    // so J_i = M^-1 with the *same* M collapses it to Omega identically. The
    // rest volume m_j/rho0 (fluid.volumes[j]) is a different matrix wherever
    // rho_j != rho0 -- i.e. exactly at the free surface, where the density
    // falls to ~606 and where the correction is supposed to do its work.
    accumulateOuter(disp,
                    fluid.density0 * fluid.volumes[neighbor] /
                        fluid.densities[neighbor] * w,
                    fluid.volumes[neighbor] * w);
  }

  forEachBoundaryNeighbor(
      fluid, particle, [&](std::int64_t slot, std::int64_t /*body*/) {
        Real disp[3];
        boundaryDisplacement(fluid, particle, slot, disp);
        const Real w = SimulationKernel::W(
            std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]),
            fluid.support_radius, fluid.sim2d, fluid.kernel_method);
        accumulateOuter(disp, fluid.boundary_volumes[slot] * w,
                        fluid.boundary_volumes[slot] * w);
      });

  // 2-D simulations never populate the z-row/column above (all displacements
  // have z == 0), which would otherwise leave the z-diagonal exactly zero and
  // the 3x3 singular. Hold it at identity so the inverse only ever acts on
  // the populated x/y block.
  if (fluid.sim2d) {
    accumulated[8] = Real{1};
    accumulated_rest[8] = Real{1};
  }

  // A relative threshold, not invert3x3's exact-zero test: the accumulated
  // matrix is a sum of w_ij >= 0 times outer(x_ij, x_ij), so its own trace is
  // the natural scale, and comparing the determinant to (trace/3)^3 catches
  // the near-planar/near-collinear neighbourhoods that would otherwise
  // produce a technically-invertible but wildly amplifying J_i (the paper's
  // own motivation for falling back instead of correcting in that direction,
  // Sec. 4.2.1). Falling back to identity there means "leave this particle's
  // gradient uncorrected", never "blow it up".
  const auto invertOrIdentity = [](const Real *matrix, Real *out) {
    const Real trace = matrix[0] + matrix[4] + matrix[8];
    const Real determinant =
        matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7]) -
        matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6]) +
        matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
    const Real scale = trace / Real{3};
    const Real scale_cubed = scale * scale * scale;
    constexpr Real kConditionThreshold = Real{1.0e-6};
    Real inverse[9];
    if (!(scale_cubed > Real{0}) ||
        determinant < kConditionThreshold * scale_cubed ||
        !invert3x3(matrix, inverse)) {
      std::memset(out, 0, 9 * sizeof(Real));
      out[0] = out[4] = out[8] = Real{1};
      return;
    }
    std::memcpy(out, inverse, sizeof(inverse));
  };
  invertOrIdentity(accumulated, matrix_out + kCorrectionSph);
  invertOrIdentity(accumulated_rest, matrix_out + kCorrectionRest);
}

} // namespace

void computeGradientCorrectionMatrices(const FluidModelView &fluid,
                                       Real *correction_matrices) {
  const std::int64_t capacity = fluid.capacity;
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < capacity; ++particle) {
    computeGradientCorrectionMatrixForParticle(fluid, particle,
                                               correction_matrices + kCorrectionMatrixStride * particle);
  }
}

void computeGradientCorrectionMatricesReplay(const FluidModelView &fluid,
                                             Real *correction_matrices) {
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    computeGradientCorrectionMatrixForParticle(fluid, particle,
                                               correction_matrices + kCorrectionMatrixStride * particle);
  }
}

// Eq. (34): grad Phi_k(x_i) for every boundary contact, written to its own
// buffer. It replaces V_k grad W_ik in the boundary pressure force and nowhere
// else -- in particular not in the density-change predictor, which has to keep
// matching the density the plain kernel sum measures.
void correctBoundaryVolumeGradients(const FluidModelView &fluid,
                                    const Real *correction_matrices,
                                    Real *boundary_volume_gradient_corrected) {
  if (boundary_volume_gradient_corrected == nullptr ||
      correction_matrices == nullptr)
    return;
  const std::int64_t count = fluid.active_count;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (!fluid.active[i])
      continue;
    const Real *matrix =
        correctionMatrix(correction_matrices, i, kCorrectionSph);
    const std::int64_t contacts = boundaryNeighborCount(fluid, i);
    for (std::int64_t ordinal = 0; ordinal < contacts; ++ordinal) {
      std::int64_t slot = 0;
      std::int64_t body = 0;
      if (!boundaryNeighbor(fluid, i, ordinal, slot, body))
        continue;
      Real disp[3];
      boundaryDisplacement(fluid, i, slot, disp);
      const Real distance =
          std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]);
      const Real kernel_value = SimulationKernel::W(
          distance, fluid.support_radius, fluid.sim2d, fluid.kernel_method);
      // Same slot indexing the density pass used for the plain cache.
      const std::int64_t index =
          hasVolumeMapBoundary(fluid)
              ? slot
              : fluid.neighborhood.boundary_neighbor_offsets[i] + ordinal;
      correctedVolumeGradientAtI(matrix, disp, kernel_value,
                                 fluid.boundary_volumes[slot],
                                 boundary_volume_gradient_corrected + 3 * index);
    }
  }
}

} // namespace hagelslag
