#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

void computeDFSPHFactorForParticle(const FluidModelView &fluid,
                                   std::int64_t particle, Real *factors) {
  Real gradient_sum[3] = {Real{0}, Real{0}, Real{0}};
  Real denominator = Real{0};
  const std::int64_t begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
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
  forEachBoundaryNeighbor(
      fluid, particle, [&](std::int64_t boundary, std::int64_t /*body*/) {
        Real displacement[3];
        Real gradient[3];
        boundaryDisplacement(fluid, particle, boundary, displacement);
        SimulationKernel::gradW(displacement, fluid.support_radius, gradient,
                                fluid.sim2d, fluid.kernel_method);
        gradient_sum[0] += fluid.boundary_volumes[boundary] * gradient[0];
        gradient_sum[1] += fluid.boundary_volumes[boundary] * gradient[1];
        gradient_sum[2] += fluid.boundary_volumes[boundary] * gradient[2];
      });
  denominator += gradient_sum[0] * gradient_sum[0] +
                 gradient_sum[1] * gradient_sum[1] +
                 gradient_sum[2] * gradient_sum[2];
  factors[particle] =
      denominator > Real{1.0e-5} ? Real{1} / denominator : Real{0};
}

} // namespace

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
