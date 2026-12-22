#include "hagelslag/geometry/_particle_sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <omp.h>

namespace hagelslag {

namespace {

std::vector<Real> rectilinearAxisPositions(Real minimum, Real maximum,
                                           Real spacing,
                                           std::int32_t requested_count) {
  const Real extent = maximum - minimum;
  // Scale the tolerance to the magnitudes being compared. A fixed absolute
  // epsilon does not survive a change of precision: at float, representing an
  // extent of order one already costs ~1e-7, a hundred times a literal 1e-9,
  // so a scene that samples cleanly in double throws here in float.
  const Real epsilon =
      std::max(Real{1.0e-9}, std::numeric_limits<Real>::epsilon() * Real{8} *
                                 std::max(std::abs(extent), std::abs(spacing)));
  const bool has_requested_count = requested_count > 0;
  const std::int32_t count =
      has_requested_count
          ? requested_count
          : static_cast<std::int32_t>(std::floor((extent + epsilon) / spacing));
  if (count <= 0)
    return {};

  Real first_position;
  if (has_requested_count) {
    const Real required_extent = static_cast<Real>(count + 1) * spacing;
    if (required_extent > extent + epsilon) {
      throw std::invalid_argument(
          "fluid extent is too small for the requested particle count");
    }
    first_position = minimum + spacing;
  } else {
    const Real occupied_extent = static_cast<Real>(count) * spacing;
    const Real clearance = Real{0.5} * (extent - occupied_extent);
    first_position = minimum + clearance + Real{0.5} * spacing;
  }
  std::vector<Real> positions(static_cast<std::size_t>(count));
  for (std::int32_t index = 0; index < count; ++index) {
    positions[static_cast<std::size_t>(index)] =
        first_position + static_cast<Real>(index) * spacing;
  }
  return positions;
}

void appendInsidePoint(const SignedDistanceGeometry &geometry,
                       const Real *position, bool simulation_2d,
                       std::vector<Real> &positions) {
  const Real distance = simulation_2d ? geometry.signedDistance2D(position)
                                      : geometry.signedDistance(position);
  if (distance < Real{0}) {
    positions.insert(positions.end(), position, position + 3);
  }
}

void sampleCubic(const FluidBlock &fluid_block, std::vector<Real> &positions) {
  const AxisAlignedBoundingBox bounds = fluid_block.geometry->bounds();
  std::array<std::vector<Real>, 3> axes;
  for (int axis = 0; axis < 2; ++axis) {
    axes[axis] = rectilinearAxisPositions(
        bounds.minimum[axis], bounds.maximum[axis], fluid_block.spacing[axis],
        fluid_block.particle_counts[axis]);
  }
  if (fluid_block.simulation_2d) {
    axes[2] = {Real{0}};
  } else {
    axes[2] = rectilinearAxisPositions(bounds.minimum[2], bounds.maximum[2],
                                       fluid_block.spacing[2],
                                       fluid_block.particle_counts[2]);
  }
  if (axes[0].empty() || axes[1].empty() || axes[2].empty())
    return;

  // Two-pass parallel filtering avoids synchronization inside the lattice
  // loop and writes each thread's accepted particles contiguously.
  const std::int64_t candidate_count =
      static_cast<std::int64_t>(axes[0].size()) *
      static_cast<std::int64_t>(axes[1].size()) *
      static_cast<std::int64_t>(axes[2].size());
  const int thread_count = std::max(1, omp_get_max_threads());
  std::vector<std::vector<Real>> thread_positions(
      static_cast<std::size_t>(thread_count));
#pragma omp parallel
  {
    const int thread = omp_get_thread_num();
    std::vector<Real> &local =
        thread_positions[static_cast<std::size_t>(thread)];
#pragma omp for schedule(static)
    for (std::int64_t candidate = 0; candidate < candidate_count; ++candidate) {
      std::int64_t remaining = candidate;
      const std::int64_t z =
          remaining % static_cast<std::int64_t>(axes[2].size());
      remaining /= static_cast<std::int64_t>(axes[2].size());
      const std::int64_t y =
          remaining % static_cast<std::int64_t>(axes[1].size());
      const std::int64_t x =
          remaining / static_cast<std::int64_t>(axes[1].size());
      const Real point[3] = {axes[0][static_cast<std::size_t>(x)],
                             axes[1][static_cast<std::size_t>(y)],
                             axes[2][static_cast<std::size_t>(z)]};
      appendInsidePoint(*fluid_block.geometry, point, fluid_block.simulation_2d,
                        local);
    }
  }
  std::size_t accepted_values = 0;
  for (const std::vector<Real> &local : thread_positions) {
    accepted_values += local.size();
  }
  positions.reserve(accepted_values);
  for (std::vector<Real> &local : thread_positions) {
    positions.insert(positions.end(), local.begin(), local.end());
  }
}

void sampleSPlisHSPlasHPattern(const FluidBlock &fluid_block,
                               std::vector<Real> &positions) {
  const AxisAlignedBoundingBox bounds = fluid_block.geometry->bounds();
  const Real radius = Real{0.5} * fluid_block.particle_diameter;
  const Real diameter = fluid_block.particle_diameter;
  const Real epsilon = Real{1.0e-9};
  Real x_shift = diameter;
  Real y_shift = diameter;
  if (fluid_block.sampling_mode == VolumeSamplingMode::Staggered) {
    y_shift = std::sqrt(Real{3}) * radius + epsilon;
  } else {
    x_shift = std::sqrt(Real{6}) * diameter / Real{3} + epsilon;
    y_shift = std::sqrt(Real{3}) * radius + epsilon;
  }

  Real extent[3] = {bounds.maximum[0] - bounds.minimum[0],
                    bounds.maximum[1] - bounds.minimum[1],
                    bounds.maximum[2] - bounds.minimum[2]};
  if (fluid_block.sampling_mode == VolumeSamplingMode::Staggered) {
    extent[0] -= diameter;
    extent[2] -= diameter;
  } else {
    extent[0] -= x_shift;
    extent[2] -= diameter;
  }
  const int steps_x = static_cast<int>(std::round(extent[0] / x_shift)) - 1;
  const int steps_y = static_cast<int>(std::round(extent[1] / y_shift)) - 1;
  int steps_z = static_cast<int>(std::round(extent[2] / diameter)) - 1;
  if (fluid_block.simulation_2d)
    steps_z = 1;
  if (steps_x <= 1 || steps_y <= 1 || steps_z <= 0)
    return;

  const Real start[3] = {
      bounds.minimum[0] + diameter, bounds.minimum[1] + diameter,
      fluid_block.simulation_2d ? Real{0} : bounds.minimum[2] + diameter};
  for (int x = 0; x < steps_x; ++x) {
    for (int y = 0; y < steps_y; ++y) {
      for (int z = 0; z < steps_z; ++z) {
        Real point[3] = {start[0] + static_cast<Real>(x) * x_shift,
                         start[1] + static_cast<Real>(y) * y_shift,
                         start[2] + static_cast<Real>(z) * diameter};
        if (fluid_block.sampling_mode == VolumeSamplingMode::Staggered) {
          if (y % 2 == 0 && !fluid_block.simulation_2d) {
            point[2] += radius;
          } else {
            point[0] += radius;
          }
        } else {
          if (!fluid_block.simulation_2d)
            point[2] += radius;
          if (x % 2 != 0 && !fluid_block.simulation_2d) {
            point[2] +=
                diameter / (Real{2} * (y % 2 != 0 ? Real{-1} : Real{1}));
          }
          if (y % 2 == 0)
            point[0] += Real{0.5} * x_shift;
        }
        appendInsidePoint(*fluid_block.geometry, point,
                          fluid_block.simulation_2d, positions);
      }
    }
  }
}

void initializeVelocities(const FluidBlock &fluid_block,
                          FluidInitialState &state) {
  const std::int64_t particle_count = state.particleCount();
  state.velocities.resize(static_cast<std::size_t>(3 * particle_count));
  Real center_of_mass[3] = {Real{0}, Real{0}, Real{0}};
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    for (int component = 0; component < 3; ++component) {
      center_of_mass[component] += state.positions[3 * particle + component];
    }
  }
  if (particle_count > 0) {
    for (Real &component : center_of_mass) {
      component /= static_cast<Real>(particle_count);
    }
  }
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < particle_count; ++particle) {
    const Real offset[3] = {
        state.positions[3 * particle] - center_of_mass[0],
        state.positions[3 * particle + 1] - center_of_mass[1],
        state.positions[3 * particle + 2] - center_of_mass[2]};
    const std::array<Real, 3> &angular = fluid_block.initial_angular_velocity;
    state.velocities[3 * particle] = fluid_block.initial_velocity[0] +
                                     angular[1] * offset[2] -
                                     angular[2] * offset[1];
    state.velocities[3 * particle + 1] = fluid_block.initial_velocity[1] +
                                         angular[2] * offset[0] -
                                         angular[0] * offset[2];
    state.velocities[3 * particle + 2] = fluid_block.simulation_2d
                                             ? Real{0}
                                             : fluid_block.initial_velocity[2] +
                                                   angular[0] * offset[1] -
                                                   angular[1] * offset[0];
  }
}

} // namespace

FluidInitialState VolumeSampling::sample(const FluidBlock &fluid_block) {
  FluidInitialState result;
  if (fluid_block.sampling_mode == VolumeSamplingMode::Cubic) {
    sampleCubic(fluid_block, result.positions);
  } else {
    sampleSPlisHSPlasHPattern(fluid_block, result.positions);
  }
  const std::int64_t particle_count =
      static_cast<std::int64_t>(result.positions.size() / 3);
  // A particle owns exactly its lattice cell, so the total mass is
  // rho0 * (sampled volume).
  const Real particle_volume =
      fluid_block.simulation_2d
          ? fluid_block.particle_diameter * fluid_block.particle_diameter
          : fluid_block.particle_diameter * fluid_block.particle_diameter *
                fluid_block.particle_diameter;
  result.volumes.assign(static_cast<std::size_t>(particle_count),
                        particle_volume);
  initializeVelocities(fluid_block, result);
  return result;
}

} // namespace hagelslag
