#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <omp.h>

#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

void computeDFSPHFactorForParticle(const FluidModelView &fluid,
                                   std::int64_t particle, Real *factors) {
  Real gradient_sum[3] = {Real{0}, Real{0}, Real{0}};
  Real denominator = Real{0};
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  // See NeighborhoodData::fluid_volume_gradient_scale. With gradient = s * dx
  // the squared norm is s^2 * |dx|^2, so the denominator needs no vector at
  // all.
  const Real *scale_all = fluid.neighborhood.fluid_volume_gradient_scale;
  if (scale_all != nullptr) {
    const Real xi = fluid.positions[3 * particle + 0];
    const Real yi = fluid.positions[3 * particle + 1];
    const Real zi = fluid.positions[3 * particle + 2];
#pragma omp simd reduction(+ : denominator, gradient_sum[:3])
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t neighbor = static_cast<std::int64_t>(
          fluid.neighborhood.fluid_neighbor_indices[edge]);
      const Real scale = scale_all[edge];
      const Real gx = scale * (xi - fluid.positions[3 * neighbor + 0]);
      const Real gy = scale * (yi - fluid.positions[3 * neighbor + 1]);
      const Real gz = scale * (zi - fluid.positions[3 * neighbor + 2]);
      denominator += gx * gx + gy * gy + gz * gz;
      gradient_sum[0] += gx;
      gradient_sum[1] += gy;
      gradient_sum[2] += gz;
    }
  } else {
#pragma omp simd reduction(+ : denominator, gradient_sum[:3])
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const Real *volume_gradient =
          fluid.neighborhood.fluid_volume_gradient + 3 * edge;
      denominator += volume_gradient[0] * volume_gradient[0] +
                     volume_gradient[1] * volume_gradient[1] +
                     volume_gradient[2] * volume_gradient[2];
      gradient_sum[0] += volume_gradient[0];
      gradient_sum[1] += volume_gradient[1];
      gradient_sum[2] += volume_gradient[2];
    }
  }
  // Density assembly has already evaluated and stored V_b * grad W for every
  // valid boundary contact in this exact neighbourhood. The DFSPH factor uses
  // that same term, so reusing it avoids another kernel evaluation (including
  // its distance calculation) for every boundary contact. A factor is only
  // assembled after the density pass, which establishes this cache as part of
  // the neighbourhood data contract.
  const std::int64_t boundary_count = boundaryNeighborCount(fluid, particle);
  for (std::int64_t ordinal = 0; ordinal < boundary_count; ++ordinal) {
    std::int64_t boundary;
    std::int64_t body;
    if (!boundaryNeighbor(fluid, particle, ordinal, boundary, body))
      continue;
    const Real *volume_gradient =
        boundaryVolumeGradient(fluid, particle, ordinal, boundary);
    gradient_sum[0] += fluid.boundary_pressure_weight * volume_gradient[0];
    gradient_sum[1] += fluid.boundary_pressure_weight * volume_gradient[1];
    gradient_sum[2] += fluid.boundary_pressure_weight * volume_gradient[2];
  }
  denominator += gradient_sum[0] * gradient_sum[0] +
                 gradient_sum[1] * gradient_sum[1] +
                 gradient_sum[2] * gradient_sum[2];
  factors[particle] =
      denominator > Real{1.0e-5} ? Real{1} / denominator : Real{0};
}

void computeDFSPHFactor(const FluidModelView &fluid, Real *factors) {
#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, fluid.active_count);
    for (std::int64_t particle = range.begin; particle < range.end;
         ++particle) {
      computeDFSPHFactorForParticle(fluid, particle, factors);
    }
  }
}

void computeDFSPHFactorReplay(const FluidModelView &fluid, Real *factors) {
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    computeDFSPHFactorForParticle(fluid, particle, factors);
  }
}

} // namespace hagelslag
