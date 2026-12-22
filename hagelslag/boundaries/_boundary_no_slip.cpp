#include "hagelslag/boundaries/_boundary_no_slip.h"

#include <cmath>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {

namespace {

bool hasMirroredWall(const FluidModelView &fluid, const Real *wall_velocities,
                     std::int64_t sample_count) {
  return hasParticleSampleBoundary(fluid) && wall_velocities != nullptr &&
         sample_count > 0 &&
         fluid.neighborhood.boundary_neighbor_offsets != nullptr;
}

// Transposes the fluid -> boundary lists into boundary sample -> fluid
// particle rows. Integers only: every Real write of the replay is an explicit
// scalar store, which keeps the reverse pass differentiable (a zero-fill over
// a Real array lowers to a memset Enzyme cannot type).
void transposeBoundaryNeighbors(const FluidModelView &fluid,
                                std::int64_t sample_count,
                                std::int64_t *row_offsets,
                                std::int64_t *cursors,
                                std::int32_t *fluid_indices) {
  const std::int64_t *offsets = fluid.neighborhood.boundary_neighbor_offsets;
  const unsigned int *indices = fluid.neighborhood.boundary_neighbor_indices;
  const std::int64_t particle_count = fluid.active_count;
  const std::int64_t edge_count = offsets[particle_count];
  for (std::int64_t sample = 0; sample <= sample_count; ++sample)
    row_offsets[sample] = 0;
  for (std::int64_t edge = 0; edge < edge_count; ++edge)
    ++row_offsets[static_cast<std::int64_t>(indices[edge]) + 1];
  for (std::int64_t sample = 0; sample < sample_count; ++sample)
    row_offsets[sample + 1] += row_offsets[sample];
  for (std::int64_t sample = 0; sample < sample_count; ++sample)
    cursors[sample] = row_offsets[sample];
  for (std::int64_t i = 0; i < particle_count; ++i) {
    if (!fluid.active[i])
      continue;
    for (std::int64_t edge = offsets[i]; edge < offsets[i + 1]; ++edge) {
      const std::int64_t sample = static_cast<std::int64_t>(indices[edge]);
      fluid_indices[cursors[sample]++] = static_cast<std::int32_t>(i);
    }
  }
}

inline void mirrorSampleVelocity(const FluidModelView &fluid,
                                 const Real *wall_velocities,
                                 std::int64_t sample,
                                 const std::int64_t *row_offsets,
                                 const std::int32_t *fluid_indices,
                                 Real *out) {
  const Real *wall = wall_velocities + 3 * sample;
  Real weight_sum = Real{0};
  Real sum_x = Real{0};
  Real sum_y = Real{0};
  Real sum_z = Real{0};
  for (std::int64_t edge = row_offsets[sample]; edge < row_offsets[sample + 1];
       ++edge) {
    const std::int64_t i = static_cast<std::int64_t>(fluid_indices[edge]);
    Real dx[3];
    boundaryDisplacement(fluid, i, sample, dx);
    const Real distance =
        std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
    const Real weight = SimulationKernel::W(distance, fluid.support_radius,
                                            fluid.sim2d, fluid.kernel_method);
    if (weight <= Real{0})
      continue;
    weight_sum += weight;
    sum_x += weight * fluid.velocities[3 * i];
    sum_y += weight * fluid.velocities[3 * i + 1];
    sum_z += weight * fluid.velocities[3 * i + 2];
  }
  // A sample the fluid cannot see -- an inner wall layer, or a wall that no
  // fluid has reached -- has nothing to mirror, so it keeps the wall's own
  // velocity. It also contributes nothing to any fluid particle's viscous
  // sum, since a zero Shepard weight here means a zero kernel there.
  if (!(weight_sum > Real{0})) {
    out[3 * sample] = wall[0];
    out[3 * sample + 1] = wall[1];
    out[3 * sample + 2] = wall[2];
    return;
  }
  const Real inverse = Real{1} / weight_sum;
  out[3 * sample] = Real{2} * wall[0] - sum_x * inverse;
  out[3 * sample + 1] = Real{2} * wall[1] - sum_y * inverse;
  out[3 * sample + 2] = Real{2} * wall[2] - sum_z * inverse;
}

} // namespace

void computeNoSlipBoundaryVelocitiesReplay(const FluidModelView &fluid,
                                           const Real *wall_velocities,
                                           std::int64_t sample_count,
                                           std::int64_t *row_offsets,
                                           std::int64_t *cursors,
                                           std::int32_t *fluid_indices,
                                           Real *out) {
  if (!hasMirroredWall(fluid, wall_velocities, sample_count))
    return;
  transposeBoundaryNeighbors(fluid, sample_count, row_offsets, cursors,
                             fluid_indices);
  for (std::int64_t sample = 0; sample < sample_count; ++sample)
    mirrorSampleVelocity(fluid, wall_velocities, sample, row_offsets,
                         fluid_indices, out);
}

void BoundaryNoSlipVelocities::update(const FluidModelView &fluid,
                                      const Real *wall_velocities,
                                      std::int64_t sample_count) {
  if (!hasMirroredWall(fluid, wall_velocities, sample_count)) {
    velocities_.clear();
    return;
  }
  row_offsets_.resize(static_cast<std::size_t>(sample_count) + 1);
  cursors_.resize(static_cast<std::size_t>(sample_count));
  fluid_indices_.resize(static_cast<std::size_t>(
      fluid.neighborhood.boundary_neighbor_offsets[fluid.active_count]));
  transposeBoundaryNeighbors(fluid, sample_count, row_offsets_.data(),
                             cursors_.data(), fluid_indices_.data());
  velocities_.resize(static_cast<std::size_t>(3 * sample_count));
#pragma omp parallel for schedule(static)
  for (std::int64_t sample = 0; sample < sample_count; ++sample)
    mirrorSampleVelocity(fluid, wall_velocities, sample, row_offsets_.data(),
                         fluid_indices_.data(), velocities_.data());
}

} // namespace hagelslag
