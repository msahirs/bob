#pragma once

#include <cmath>
#include <cstdint>

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_kernels.h"

namespace hagelslag {

// Shepard interpolation of the fluid velocity at an arbitrary point, over the
// fluid neighbours of `particle` (and the particle itself). This is the
// vtilde of Adami, Hu & Adams (2012); mirroring it about the wall is what
// turns a friction force into a boundary condition, because it makes the
// interpolated velocity *at the wall surface* equal the wall velocity to
// first order. Falls back to the particle's own velocity where no neighbour
// carries weight, which mirrors to exactly the wall velocity.
inline void shepardFluidVelocity(const FluidModelView &fluid,
                                 std::int64_t particle, const Real *point,
                                 Real *result) {
  Real weight_sum = Real{0};
  Real weighted[3] = {Real{0}, Real{0}, Real{0}};
  const auto accumulate = [&](std::int64_t j) {
    const Real dx[3] = {point[0] - fluid.positions[3 * j + 0],
                        point[1] - fluid.positions[3 * j + 1],
                        point[2] - fluid.positions[3 * j + 2]};
    const Real distance =
        std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
    const Real weight = SimulationKernel::W(distance, fluid.support_radius,
                                            fluid.sim2d, fluid.kernel_method);
    if (weight <= Real{0})
      return;
    weight_sum += weight;
    for (int c = 0; c < 3; ++c)
      weighted[c] += weight * fluid.velocities[3 * j + c];
  };
  accumulate(particle);
  const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge)
    accumulate(static_cast<std::int64_t>(
        fluid.neighborhood.fluid_neighbor_indices[edge]));
  if (!(weight_sum > Real{0})) {
    for (int c = 0; c < 3; ++c)
      result[c] = fluid.velocities[3 * particle + c];
    return;
  }
  const Real inverse = Real{1} / weight_sum;
  for (int c = 0; c < 3; ++c)
    result[c] = weighted[c] * inverse;
}

} // namespace hagelslag
