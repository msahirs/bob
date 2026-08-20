#include "hagelslag/boundaries/_boundary_no_slip.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {

void computeNoSlipBoundaryVelocitiesReplay(const FluidModelView &fluid,
                                           const Real *wall_velocities,
                                           std::int64_t sample_count,
                                           std::int64_t *row_offsets,
                                           std::int64_t *cursors,
                                           std::int32_t *fluid_indices,
                                           Real *out) {
  if (!hasParticleSampleBoundary(fluid) || wall_velocities == nullptr ||
      sample_count <= 0 ||
      fluid.neighborhood.boundary_neighbor_offsets == nullptr) {
    return;
  }
  const std::int64_t *offsets = fluid.neighborhood.boundary_neighbor_offsets;
  const unsigned int *indices = fluid.neighborhood.boundary_neighbor_indices;
  const std::int64_t particle_count = fluid.active_count;
  const std::int64_t edge_count = offsets[particle_count];

  // Transposed the same way as the threaded path, so replay accumulates in
  // the same order and reproduces the forward step bit for bit. Only integers
  // are scattered here; every Real write below is an explicit scalar store,
  // which keeps the reverse pass differentiable (a zero-fill over a Real
  // array lowers to a memset Enzyme cannot type).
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

  for (std::int64_t sample = 0; sample < sample_count; ++sample) {
    const Real *wall = wall_velocities + 3 * sample;
    Real weight_sum = Real{0};
    Real sum_x = Real{0};
    Real sum_y = Real{0};
    Real sum_z = Real{0};
    for (std::int64_t edge = row_offsets[sample];
         edge < row_offsets[sample + 1]; ++edge) {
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
    if (!(weight_sum > Real{0})) {
      out[3 * sample] = wall[0];
      out[3 * sample + 1] = wall[1];
      out[3 * sample + 2] = wall[2];
      continue;
    }
    const Real inverse = Real{1} / weight_sum;
    out[3 * sample] = Real{2} * wall[0] - sum_x * inverse;
    out[3 * sample + 1] = Real{2} * wall[1] - sum_y * inverse;
    out[3 * sample + 2] = Real{2} * wall[2] - sum_z * inverse;
  }
}

void BoundaryNoSlipVelocities::buildTranspose(const FluidModelView &fluid,
                                             std::int64_t sample_count) {
  const std::int64_t particle_count = fluid.active_count;
  const std::int64_t *offsets =
      fluid.neighborhood.boundary_neighbor_offsets;
  const unsigned int *indices =
      fluid.neighborhood.boundary_neighbor_indices;
  const std::int64_t edge_count = offsets[particle_count];

  row_offsets_.assign(static_cast<std::size_t>(sample_count) + 1,
                      std::int64_t{0});
  for (std::int64_t edge = 0; edge < edge_count; ++edge)
    ++row_offsets_[static_cast<std::size_t>(indices[edge]) + 1];
  for (std::int64_t sample = 0; sample < sample_count; ++sample)
    row_offsets_[sample + 1] += row_offsets_[sample];

  fluid_indices_.resize(static_cast<std::size_t>(edge_count));
  std::vector<std::int64_t> cursor(row_offsets_.begin(), row_offsets_.end() - 1);
  for (std::int64_t i = 0; i < particle_count; ++i) {
    if (!fluid.active[i])
      continue;
    for (std::int64_t edge = offsets[i]; edge < offsets[i + 1]; ++edge) {
      const std::int64_t sample = static_cast<std::int64_t>(indices[edge]);
      fluid_indices_[static_cast<std::size_t>(cursor[sample]++)] =
          static_cast<std::int32_t>(i);
    }
  }
}

void BoundaryNoSlipVelocities::update(const FluidModelView &fluid,
                                      const Real *wall_velocities,
                                      std::int64_t sample_count) {
  if (!hasParticleSampleBoundary(fluid) || wall_velocities == nullptr ||
      sample_count <= 0 ||
      fluid.neighborhood.boundary_neighbor_offsets == nullptr) {
    velocities_.clear();
    return;
  }

  buildTranspose(fluid, sample_count);
  velocities_.resize(static_cast<std::size_t>(3 * sample_count));

#pragma omp parallel for schedule(static)
  for (std::int64_t sample = 0; sample < sample_count; ++sample) {
    const Real *wall = wall_velocities + 3 * sample;
    Real *out = velocities_.data() + 3 * sample;

    Real weight_sum = Real{0};
    Real weighted_velocity[3] = {Real{0}, Real{0}, Real{0}};
    const std::int64_t begin = row_offsets_[sample];
    const std::int64_t end = row_offsets_[sample + 1];
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t i = fluid_indices_[static_cast<std::size_t>(edge)];
      Real dx[3];
      boundaryDisplacement(fluid, i, sample, dx);
      const Real distance =
          std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
      const Real weight = SimulationKernel::W(distance, fluid.support_radius,
                                              fluid.sim2d, fluid.kernel_method);
      if (weight <= Real{0})
        continue;
      weight_sum += weight;
      for (int component = 0; component < 3; ++component)
        weighted_velocity[component] +=
            weight * fluid.velocities[3 * i + component];
    }

    // A sample the fluid cannot see -- an inner wall layer, or a wall that no
    // fluid has reached -- has nothing to mirror, so it keeps the wall's own
    // velocity. It also contributes nothing to any fluid particle's viscous
    // sum, since a zero Shepard weight here means a zero kernel there.
    if (!(weight_sum > Real{0})) {
      out[0] = wall[0];
      out[1] = wall[1];
      out[2] = wall[2];
      continue;
    }
    const Real inverse_weight_sum = Real{1} / weight_sum;
    for (int component = 0; component < 3; ++component)
      out[component] = Real{2} * wall[component] -
                       weighted_velocity[component] * inverse_weight_sum;
  }
}

} // namespace hagelslag
