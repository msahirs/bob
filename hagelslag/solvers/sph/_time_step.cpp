#include "hagelslag/solvers/sph/_time_step.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"
#include "hagelslag/forces/viscosity/_viscosity_standard.h"
#include "hagelslag/forces/viscosity/_viscosity_weiler2018.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

struct ParallelParticleLoop {
  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        operation(particle);
      }
    }
  }

  template <typename Operation>
  void uniform(std::int64_t count, const Operation &operation) const {
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle);
  }
};

struct SerialParticleLoop {
  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      operation(particle);
    }
  }

  template <typename Operation>
  void uniform(std::int64_t count, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle);
  }
};

template <typename ParticleLoop>
void computeDensitiesAndNeighborhoodDataWith(
    const FluidModelView &fluid, Real *densities, Real *neighbor_counts,
    Real *fluid_volume_gradient, const ParticleLoop &for_particles) {
  const int64_t n = fluid.active_count;
  const Real w0 = SimulationKernel::W(Real{0.0}, fluid.support_radius,
                                      fluid.sim2d, fluid.kernel_method);
  for_particles.gather(fluid, [&](int64_t i) {
    Real rho_sum = fluid.active[i] ? fluid.volumes[i] * w0 : Real{0.0};
    Real count = Real{0.0};
    {
      const bool active_i = fluid.active[i];
      Real *volume_gradient_row =
          fluid_volume_gradient +
          3 * fluid.neighborhood.fluid_neighbor_offsets[i];
      const std::int64_t row_size =
          fluid.neighborhood.fluid_neighbor_offsets[i + 1] -
          fluid.neighborhood.fluid_neighbor_offsets[i];
      const unsigned int *neighbor_index_row =
          fluid.neighborhood.fluid_neighbor_indices +
          fluid.neighborhood.fluid_neighbor_offsets[i];
      for (std::int64_t k = 0; k < row_size; ++k) {
        const unsigned int j_u = neighbor_index_row[k];
        const int64_t j = static_cast<int64_t>(j_u);
        if (!active_i || j < 0 || j >= n || !fluid.active[j]) {
          Real *volume_gradient = volume_gradient_row + 3 * k;
          volume_gradient[0] = volume_gradient[1] = volume_gradient[2] =
              Real{0};
          continue;
        }
        Real dx[3], grad[3];
        displacement(fluid.positions, i, j, dx);
        const Real kernel_value = SimulationKernel::WAndGrad(
            dx, fluid.support_radius, grad, fluid.sim2d, fluid.kernel_method);
        rho_sum += fluid.volumes[j] * kernel_value;
        Real *volume_gradient = volume_gradient_row + 3 * k;
        volume_gradient[0] = fluid.volumes[j] * grad[0];
        volume_gradient[1] = fluid.volumes[j] * grad[1];
        volume_gradient[2] = fluid.volumes[j] * grad[2];
        count += Real{1.0};
      }
    }
    if (fluid.active[i]) {
      const std::int64_t boundary_neighbor_count =
          boundaryNeighborCount(fluid, i);
      for (std::int64_t ordinal = 0; ordinal < boundary_neighbor_count;
           ++ordinal) {
        std::int64_t j = 0;
        std::int64_t body = 0;
        if (!boundaryNeighbor(fluid, i, ordinal, j, body))
          continue;
        Real dx[3];
        boundaryDisplacement(fluid, i, j, dx);
        const Real weighted_kernel =
            fluid.boundary_volumes[j] *
            SimulationKernel::W(
                std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]),
                fluid.support_radius, fluid.sim2d, fluid.kernel_method);
        rho_sum += weighted_kernel;
        count += Real{1.0};
      }
    }
    densities[i] = fluid.active[i] ? fluid.density0 * rho_sum : fluid.density0;
    neighbor_counts[i] = count;
  });
  if (fluid.capacity > n) {
    for_particles.uniform(fluid.capacity - n, [&](int64_t offset) {
      const int64_t particle = n + offset;
      densities[particle] = fluid.density0;
      neighbor_counts[particle] = Real{0};
    });
  }
}

} // namespace

void computeDensitiesAndNeighborhoodData(const FluidModelView &fluid,
                                         Real *densities, Real *neighbor_counts,
                                         Real *fluid_volume_gradient) {
  computeDensitiesAndNeighborhoodDataWith(fluid, densities, neighbor_counts,
                                          fluid_volume_gradient,
                                          ParallelParticleLoop{});
}

void computeDensitiesAndNeighborhoodDataSerial(const FluidModelView &fluid,
                                               Real *densities,
                                               Real *neighbor_counts,
                                               Real *fluid_volume_gradient) {
  computeDensitiesAndNeighborhoodDataWith(fluid, densities, neighbor_counts,
                                          fluid_volume_gradient,
                                          SerialParticleLoop{});
}

namespace {

void initializeAcceleration(const FluidModelView &fluid,
                            const SimulationParameters &parameters,
                            std::int64_t particle, Real *accelerations) {
  const bool active = particle < fluid.active_count && fluid.active[particle];
  accelerations[3 * particle] = active ? parameters.gravity[0] : Real{0};
  accelerations[3 * particle + 1] = active ? parameters.gravity[1] : Real{0};
  accelerations[3 * particle + 2] =
      active && !fluid.sim2d ? parameters.gravity[2] : Real{0};
}

} // namespace

void computeNonPressureForces(const FluidModelView &fluid,
                              const SimulationParameters &parameters,
                              Real time_step_size,
                              ViscosityBender2017State &bender2017_state,
                              ViscosityWeiler2018State &weiler2018_state,
                              Real *accelerations, Real *diagnostics) {
  const int64_t n = fluid.active_count;
  // Reset accelerations: gravity for active particles, zero otherwise (mirrors
  // SPlisHSPlasH clearAccelerations). Selected force modules then accumulate.
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    initializeAcceleration(fluid, parameters, i, accelerations);
  }
  if (fluid.capacity > n) {
#pragma omp parallel for schedule(static)
    for (int64_t i = n; i < fluid.capacity; ++i) {
      initializeAcceleration(fluid, parameters, i, accelerations);
    }
  }
  switch (parameters.viscosity_method) {
  case ViscosityMethod::Disabled:
    break;
  case ViscosityMethod::Standard:
    applyViscosityStandard(fluid, parameters, accelerations);
    break;
  case ViscosityMethod::Bender2017:
    diagnostics[6] = static_cast<Real>(applyViscosityBender2017(
        fluid, parameters, time_step_size, accelerations,
        bender2017_state.targetStrainRates(),
        bender2017_state.viscosityFactors(),
        bender2017_state.viscosityMultipliers()));
    break;
  case ViscosityMethod::Weiler2018:
    diagnostics[6] = static_cast<Real>(applyViscosityWeiler2018(
        fluid, parameters, time_step_size, accelerations,
        weiler2018_state.workspace()));
    break;
  }
  if (fluid.sim2d) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i)
      accelerations[3 * i + 2] = Real{0};
  }
  if (parameters.viscosity_method != ViscosityMethod::Bender2017 &&
      parameters.viscosity_method != ViscosityMethod::Weiler2018)
    diagnostics[6] = Real{1};
}

void computeNonPressureForcesSerial(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *target_strain_rates, Real *viscosity_factors,
    Real *viscosity_multipliers,
    const ViscosityWeiler2018Workspace &weiler2018_workspace,
    Real *accelerations, Real *diagnostics) {
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    initializeAcceleration(fluid, parameters, particle, accelerations);
  }
  switch (parameters.viscosity_method) {
  case ViscosityMethod::Disabled:
    break;
  case ViscosityMethod::Standard:
    applyViscosityStandardSerial(fluid, parameters, accelerations);
    break;
  case ViscosityMethod::Bender2017:
    diagnostics[6] = static_cast<Real>(applyViscosityBender2017Serial(
        fluid, parameters, time_step_size, accelerations, target_strain_rates,
        viscosity_factors, viscosity_multipliers));
    break;
  case ViscosityMethod::Weiler2018:
    diagnostics[6] = static_cast<Real>(applyViscosityWeiler2018Serial(
        fluid, parameters, time_step_size, accelerations,
        weiler2018_workspace));
    break;
  }
  if (fluid.sim2d) {
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      accelerations[3 * particle + 2] = Real{0};
    }
  }
  if (parameters.viscosity_method != ViscosityMethod::Bender2017 &&
      parameters.viscosity_method != ViscosityMethod::Weiler2018)
    diagnostics[6] = Real{1};
}

void updateTimeStepSizeCFL(const Real *velocities, const Real *accelerations,
                           const bool *active, int64_t active_count,
                           const Real *body_velocities,
                           const Real *body_angular_velocities,
                           const bool *body_dynamic,
                           const Real *body_max_distance, int64_t body_count,
                           Real dt, const SimulationParameters &parameters,
                           Real *dt_out, Real *diagnostics) {
  Real max_v2 = Real{1.0e-9};
#pragma omp parallel for reduction(max : max_v2) schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    if (!active[i])
      continue;
    const Real vx = velocities[3 * i + 0] + dt * accelerations[3 * i + 0];
    const Real vy = velocities[3 * i + 1] + dt * accelerations[3 * i + 1];
    const Real vz = velocities[3 * i + 2] + dt * accelerations[3 * i + 2];
    max_v2 = std::max(max_v2, vx * vx + vy * vy + vz * vz);
  }
  // SPlisHSPlasH includes moving Bender boundaries in its CFL limit.  Its
  // volume-map path represents the maximum point velocity as v + omega x
  // (max_distance, 0, 0); mirror that convention for every dynamic body.
  for (int64_t b = 0; b < body_count; ++b) {
    if (!body_dynamic[b])
      continue;
    const Real radius = body_max_distance[b];
    const Real vx = body_velocities[3 * b + 0];
    const Real vy = body_velocities[3 * b + 1] +
                    body_angular_velocities[3 * b + 2] * radius;
    const Real vz = body_velocities[3 * b + 2] -
                    body_angular_velocities[3 * b + 1] * radius;
    max_v2 = std::max(max_v2, vx * vx + vy * vy + vz * vz);
  }
  Real next = parameters.cfl_factor * Real{0.4} * parameters.particle_diameter /
              std::sqrt(max_v2);
  next = std::min(parameters.maximum_time_step_size,
                  std::max(parameters.minimum_time_step_size, next));
  dt_out[0] = next;
  diagnostics[7] = std::sqrt(max_v2);
}

namespace {

void integrateParticle(const Real *positions, const Real *velocities,
                       const bool *active, std::int64_t particle,
                       Real time_step_size, Real *output_positions,
                       Real *output_velocities, bool simulation_2d) {
  if (!active[particle])
    return;
  for (int component = 0; component < 3; ++component) {
    output_positions[3 * particle + component] =
        simulation_2d && component == 2
            ? Real{0}
            : positions[3 * particle + component] +
                  time_step_size * velocities[3 * particle + component];
  }
  if (simulation_2d)
    output_velocities[3 * particle + 2] = Real{0};
}

template <typename T>
void copyFieldSerial(const T *source, T *destination, std::int64_t count) {
  if (source == destination)
    return;
  for (std::int64_t index = 0; index < count; ++index) {
    destination[index] = source[index];
  }
}

} // namespace

void integrate(const Real *positions, const Real *velocities,
               const Real *densities, const Real *volumes,
               const Real *method_state_a, const Real *method_state_b,
               const bool *active, int64_t capacity, int64_t active_count,
               Real dt, Real *positions_out, Real *velocities_out,
               Real *densities_out, Real *volumes_out, Real *method_state_a_out,
               Real *method_state_b_out, bool *active_out, Real *diagnostics,
               bool sim2d) {
  // positions/velocities (and the other buffers below) may alias their _out
  // counterparts. Copy3/Copy1 skip same-buffer
  // copies; the integration loop below reads each particle's own inputs into
  // locals before writing its output, so it is correct under aliasing
  // regardless of that skip -- unlike a direct positions_out[i] =
  // positions[i] + ... expression, which would silently depend on the loop
  // never reading data another iteration already overwrote.
  copyVectorField(positions, positions_out, capacity);
  copyVectorField(velocities, velocities_out, capacity);
  copyParticleField(densities, densities_out, capacity);
  copyParticleField(volumes, volumes_out, capacity);
  copyParticleField(method_state_a, method_state_a_out, capacity);
  copyParticleField(method_state_b, method_state_b_out, capacity);
  copyParticleField(active, active_out, capacity);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    integrateParticle(positions, velocities, active, i, dt, positions_out,
                      velocities_out, sim2d);
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

void integrateSerial(const Real *positions, const Real *velocities,
                     const Real *densities, const Real *volumes,
                     const Real *method_state_a, const Real *method_state_b,
                     const bool *active, int64_t capacity, int64_t active_count,
                     Real dt, Real *positions_out, Real *velocities_out,
                     Real *densities_out, Real *volumes_out,
                     Real *method_state_a_out, Real *method_state_b_out,
                     bool *active_out, Real *diagnostics, bool sim2d) {
  copyFieldSerial(positions, positions_out, 3 * capacity);
  copyFieldSerial(velocities, velocities_out, 3 * capacity);
  copyFieldSerial(densities, densities_out, capacity);
  copyFieldSerial(volumes, volumes_out, capacity);
  copyFieldSerial(method_state_a, method_state_a_out, capacity);
  copyFieldSerial(method_state_b, method_state_b_out, capacity);
  copyFieldSerial(active, active_out, capacity);
  for (std::int64_t particle = 0; particle < active_count; ++particle) {
    integrateParticle(positions, velocities, active, particle, dt,
                      positions_out, velocities_out, sim2d);
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

} // namespace hagelslag
