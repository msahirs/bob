#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// V_j W'(r) / r of one fluid edge: V_j grad W_ij = edgeScale * (x_i - x_j).
inline Real edgeScale(const FluidModelView &fluid, std::int64_t edge,
                      const Real *dx) {
  if (fluid.neighborhood.fluid_volume_gradient_scale != nullptr)
    return fluid.neighborhood.fluid_volume_gradient_scale[edge];
  const Real *vg = fluid.neighborhood.fluid_volume_gradient + 3 * edge;
  const Real squared = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
  return squared > Real{0}
             ? (vg[0] * dx[0] + vg[1] * dx[1] + vg[2] * dx[2]) / squared
             : Real{0};
}

// fn(j, V_j W'/r, x_i - x_j) for every fluid neighbour.
template <class Operation>
inline void forEachFluidEdge(const FluidModelView &fluid, std::int64_t i,
                         const Operation &operation) {
  const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
  for (std::int64_t edge = fluid.neighborhood.fluid_neighbor_offsets[i];
       edge < end; ++edge) {
    const std::int64_t j = static_cast<std::int64_t>(
        fluid.neighborhood.fluid_neighbor_indices[edge]);
    const Real dx[3] = {fluid.positions[3 * i] - fluid.positions[3 * j],
                        fluid.positions[3 * i + 1] - fluid.positions[3 * j + 1],
                        fluid.positions[3 * i + 2] -
                            fluid.positions[3 * j + 2]};
    operation(j, edgeScale(fluid, edge, dx), dx);
  }
}

} // namespace hagelslag
