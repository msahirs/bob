#include "hagelslag/solvers/sph/_time_step.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/forces/viscosity/_viscosity_state.h"
#include "hagelslag/forces/vorticity/_vorticity_state.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"
#include "hagelslag/solvers/sph/_particle_loop.h"

namespace hagelslag {
namespace {

template <KernelMethod Method, bool Simulation2D> struct SelectedKernel {
  static Real W(Real distance, Real support_radius) {
    if constexpr (Method == KernelMethod::PrecomputedCubic)
      return PrecomputedCubicKernel::W(distance, support_radius, Simulation2D);
    return CubicKernel::W(distance, support_radius, Simulation2D);
  }

  static Real WAndGrad(const Real *displacement, Real support_radius,
                       Real *gradient) {
    if constexpr (Method == KernelMethod::PrecomputedCubic) {
      return PrecomputedCubicKernel::WAndGrad(displacement, support_radius,
                                              gradient, Simulation2D);
    }
    return CubicKernel::WAndGrad(displacement, support_radius, gradient,
                                 Simulation2D);
  }

  static Real WAndGradScale(const Real *displacement, Real support_radius,
                            Real *gradient_scale) {
    if constexpr (Method == KernelMethod::PrecomputedCubic) {
      return PrecomputedCubicKernel::WAndGradScale(
          displacement, support_radius, gradient_scale, Simulation2D);
    }
    return CubicKernel::WAndGradScale(displacement, support_radius,
                                      gradient_scale, Simulation2D);
  }
};

// A trailing stage runs on particle i at the end of that particle's density
// work, inside the same gather, so it reuses the neighbour rows and the
// boundary contacts the density pass has just pulled into cache instead of
// re-streaming them in a pass of its own.
//
// The default does nothing, so an unfused density pass compiles to exactly
// what it did before. A caller fuses by passing a stage; nothing here knows
// which stage that is, and the stage's own unfused entry point keeps working,
// so this is a composition rather than a hardcoded pairing. See
// solvers/sph/_fused_gather.h for the two rules that say when it is legal --
// a trailing stage may read what the density pass wrote *for the same
// particle i*, and may not read anything it wrote for a neighbour j.
struct NoTrailingStage {
  void operator()(const FluidModelView &, std::int64_t) const {}
};

template <KernelMethod Method, bool Simulation2D, typename ParticleLoop,
          typename TrailingStage = NoTrailingStage>
void computeDensitiesAndNeighborhoodDataWith(
    const FluidModelView &fluid, Real *densities, Real *neighbor_counts,
    Real *fluid_volume_gradient, Real *fluid_volume_gradient_scale,
    Real *boundary_volume_gradient, const ParticleLoop &for_particles,
    const TrailingStage &trailing_stage = TrailingStage{}) {
  const int64_t n = fluid.active_count;
  const Real w0 =
      SelectedKernel<Method, Simulation2D>::W(Real{0.0}, fluid.support_radius);
  for_particles.gather(fluid, [&](int64_t i, int) {
    const std::int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t row_size =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1] - row_begin;
    Real *volume_gradient_row = fluid_volume_gradient + 3 * row_begin;
    Real *volume_scale_row = fluid_volume_gradient_scale != nullptr
                                 ? fluid_volume_gradient_scale + row_begin
                                 : nullptr;
    if (!fluid.active[i]) {
      std::fill_n(volume_gradient_row, 3 * row_size, Real{0});
      if (volume_scale_row != nullptr)
        std::fill_n(volume_scale_row, row_size, Real{0});
      densities[i] = fluid.density0;
      neighbor_counts[i] = Real{0};
      return;
    }

    Real rho_sum = fluid.volumes[i] * w0;
    Real count = Real{0.0};
    {
      const unsigned int *neighbor_index_row =
          fluid.neighborhood.fluid_neighbor_indices + row_begin;
#pragma omp simd reduction(+ : rho_sum, count)
      for (std::int64_t k = 0; k < row_size; ++k) {
        // CompactNSearch produces indices into the active prefix. Inactive
        // particles within that prefix contribute zero without introducing
        // control flow into this gather-heavy SIMD loop.
        const std::int64_t j = static_cast<std::int64_t>(neighbor_index_row[k]);
        const Real neighbor_volume =
            fluid.active[j] ? fluid.volumes[j] : Real{0};
        Real dx[3];
        displacement(fluid.positions, i, j, dx);
        Real gradient_scale;
        const Real kernel_value =
            SelectedKernel<Method, Simulation2D>::WAndGradScale(
                dx, fluid.support_radius, &gradient_scale);
        rho_sum += neighbor_volume * kernel_value;
        const Real volume_scale = neighbor_volume * gradient_scale;
        Real *volume_gradient = volume_gradient_row + 3 * k;
        volume_gradient[0] = volume_scale * dx[0];
        volume_gradient[1] = volume_scale * dx[1];
        volume_gradient[2] = volume_scale * dx[2];
        if (volume_scale_row != nullptr)
          volume_scale_row[k] = volume_scale;
        count += fluid.active[j] ? Real{1} : Real{0};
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
        Real dx[3], grad[3];
        boundaryDisplacement(fluid, i, j, dx);
        const Real kernel_value =
            SelectedKernel<Method, Simulation2D>::WAndGrad(
                dx, fluid.support_radius, grad);
        rho_sum += fluid.boundary_volumes[j] * kernel_value;
        // Cache V_b * grad W for the solver iterations, exactly as the fluid
        // loop above does. The slot index is the contact's own, so this works
        // for a neighbour list and a volume map alike.
        if (boundary_volume_gradient != nullptr) {
          const std::int64_t slot =
              hasVolumeMapBoundary(fluid)
                  ? j
                  : fluid.neighborhood.boundary_neighbor_offsets[i] + ordinal;
          Real *out = boundary_volume_gradient + 3 * slot;
          out[0] = fluid.boundary_volumes[j] * grad[0];
          out[1] = fluid.boundary_volumes[j] * grad[1];
          out[2] = fluid.boundary_volumes[j] * grad[2];
        }
        if (boundaryNeighborsCountForDeficiency(fluid))
          count += Real{1.0};
      }
    }
    densities[i] = fluid.density0 * rho_sum;
    neighbor_counts[i] = count;
    // Runs while particle i's neighbour row and boundary gradients are still
    // hot, and strictly after every write above that it is allowed to read.
    trailing_stage(fluid, i);
  });
  if (fluid.capacity > n) {
    for_particles.uniform(fluid.capacity - n, [&](int64_t offset, int) {
      const int64_t particle = n + offset;
      densities[particle] = fluid.density0;
      neighbor_counts[particle] = Real{0};
    });
  }
}

template <typename ParticleLoop, typename TrailingStage = NoTrailingStage>
void dispatchDensityKernel(const FluidModelView &fluid, Real *densities,
                           Real *neighbor_counts, Real *fluid_volume_gradient,
                           Real *fluid_volume_gradient_scale,
                           Real *boundary_volume_gradient,
                           const ParticleLoop &particle_loop,
                           const TrailingStage &trailing_stage = {}) {
  if (fluid.sim2d) {
    if (fluid.kernel_method == KernelMethod::PrecomputedCubic) {
      computeDensitiesAndNeighborhoodDataWith<KernelMethod::PrecomputedCubic,
                                              true>(
          fluid, densities, neighbor_counts, fluid_volume_gradient,
          fluid_volume_gradient_scale, boundary_volume_gradient,
          particle_loop, trailing_stage);
    } else {
      computeDensitiesAndNeighborhoodDataWith<KernelMethod::Cubic, true>(
          fluid, densities, neighbor_counts, fluid_volume_gradient,
          fluid_volume_gradient_scale, boundary_volume_gradient,
          particle_loop, trailing_stage);
    }
  } else if (fluid.kernel_method == KernelMethod::PrecomputedCubic) {
    computeDensitiesAndNeighborhoodDataWith<KernelMethod::PrecomputedCubic,
                                            false>(
        fluid, densities, neighbor_counts, fluid_volume_gradient,
        fluid_volume_gradient_scale, boundary_volume_gradient,
        particle_loop, trailing_stage);
  } else {
    computeDensitiesAndNeighborhoodDataWith<KernelMethod::Cubic, false>(
        fluid, densities, neighbor_counts, fluid_volume_gradient,
        fluid_volume_gradient_scale, boundary_volume_gradient,
        particle_loop, trailing_stage);
  }
}

} // namespace

void computeDensitiesAndNeighborhoodData(const FluidModelView &fluid,
                                         Real *densities, Real *neighbor_counts,
                                         Real *fluid_volume_gradient,
                                         Real *fluid_volume_gradient_scale,
                                         Real *boundary_volume_gradient) {
  dispatchDensityKernel(fluid, densities, neighbor_counts,
                        fluid_volume_gradient, fluid_volume_gradient_scale,
                        boundary_volume_gradient, ParallelParticleLoop{});
}

// The DFSPH factor as a trailing stage. It holds only the output pointer; all
// the arithmetic is computeDFSPHFactorForParticle, the same function the
// standalone pass calls.
namespace {
struct DFSPHFactorStage {
  Real *factors;
  void operator()(const FluidModelView &fluid, std::int64_t particle) const {
    computeDFSPHFactorForParticle(fluid, particle, factors);
  }
};
} // namespace

void computeDensitiesAndDFSPHFactor(const FluidModelView &fluid,
                                    Real *densities, Real *neighbor_counts,
                                    Real *fluid_volume_gradient,
                                    Real *fluid_volume_gradient_scale,
                                    Real *boundary_volume_gradient,
                                    Real *factors) {
  dispatchDensityKernel(fluid, densities, neighbor_counts,
                        fluid_volume_gradient, fluid_volume_gradient_scale,
                        boundary_volume_gradient, ParallelParticleLoop{},
                        DFSPHFactorStage{factors});
}

void computeDensitiesAndNeighborhoodDataReplay(const FluidModelView &fluid,
                                               Real *densities,
                                               Real *neighbor_counts,
                                               Real *fluid_volume_gradient,
                                               Real *fluid_volume_gradient_scale,
                                               Real *boundary_volume_gradient) {
  dispatchDensityKernel(fluid, densities, neighbor_counts,
                        fluid_volume_gradient, fluid_volume_gradient_scale,
                        boundary_volume_gradient,
                        DifferentiableParticleLoop{});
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

// Hydrostatic part of the mirrored wall state (Adami, Hu & Adams 2012, eq. 27):
// the wall pressure is p_wall(y) = p_i + rho0 g . (y - x_i), not just p_i. The
// p_i part is in the pressure solve (boundary_pressure_weight = 2); this is the
// rest. Integrated over a flat wall at distance s it is
//
//     a = -(lambda g + s |grad lambda| (g . n) n)
//
// with lambda = V W and |grad lambda| = V |W'| read off the contact. Without it
// a particle beside a vertical wall is only partly held against gravity and the
// fluid creeps down the walls.
template <typename ParticleLoop>
void addWallHydrostaticPressure(const FluidModelView &fluid,
                                const SimulationParameters &parameters,
                                Real *accelerations,
                                const ParticleLoop &for_particles) {
  // Surface-sampled walls (weight 1) are left as Akinci et al. define them.
  if (!(fluid.boundary_pressure_weight > Real{1}))
    return;
  const Real gravity[3] = {parameters.gravity[0], parameters.gravity[1],
                           fluid.sim2d ? Real{0} : parameters.gravity[2]};
  if (hasParticleSampleBoundary(fluid)) {
    // Lattice wall samples: eq. 27 applies sample by sample,
    // p_b / rho0 = p_i / rho0 + g . (x_b - x_i). Only static walls are
    // mirrored, so there is no body reaction.
    for_particles.gather(fluid, [&](std::int64_t i, int) {
      if (!fluid.active[i])
        return;
      const std::int64_t count = boundaryNeighborCount(fluid, i);
      for (std::int64_t ordinal = 0; ordinal < count; ++ordinal) {
        std::int64_t slot, body;
        if (!boundaryNeighbor(fluid, i, ordinal, slot, body))
          continue;
        Real dx[3], gradient[3];
        boundaryDisplacement(fluid, i, slot, dx);
        SimulationKernel::gradW(dx, fluid.support_radius, gradient,
                                fluid.sim2d, fluid.kernel_method);
        const Real head = fluid.boundary_volumes[slot] *
                          (gravity[0] * dx[0] + gravity[1] * dx[1] +
                           gravity[2] * dx[2]);
        for (int c = 0; c < 3; ++c)
          accelerations[3 * i + c] += head * gradient[c];
      }
    });
    return;
  }
  if (!hasVolumeMapBoundary(fluid) ||
      fluid.boundary_surface_distance == nullptr)
    return;
  for_particles.gather(fluid, [&](std::int64_t i, int thread) {
    if (!fluid.active[i])
      return;
    for (std::int64_t body = 0; body < fluid.boundary_body_count; ++body) {
      const std::int64_t slot = body * fluid.boundary_count + i;
      const Real volume = fluid.boundary_volumes[slot];
      if (!(volume > Real{0}))
        continue;
      Real dx[3];
      boundaryDisplacement(fluid, i, slot, dx);
      const Real distance =
          std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
      const Real lambda =
          volume * SimulationKernel::W(distance, fluid.support_radius,
                                       fluid.sim2d, fluid.kernel_method);
      Real gradient[3];
      SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                              fluid.kernel_method);
      const Real squared = gradient[0] * gradient[0] +
                           gradient[1] * gradient[1] +
                           gradient[2] * gradient[2];
      // normal_part = s |grad lambda| (g . n) n, with n = grad lambda / |...|
      Real along = Real{0};
      if (squared > Real{0})
        along = fluid.boundary_surface_distance[slot] * volume *
                (gravity[0] * gradient[0] + gravity[1] * gradient[1] +
                 gravity[2] * gradient[2]) /
                std::sqrt(squared);
      Real added[3];
      for (int c = 0; c < 3; ++c) {
        added[c] = -(lambda * gravity[c] + along * gradient[c]);
        accelerations[3 * i + c] += added[c];
      }
      if (fluid.body_force != nullptr && fluid.body_torque != nullptr &&
          fluid.body_position != nullptr && fluid.body_dynamic[body]) {
        const Real mass = fluid.density0 * fluid.volumes[i];
        const Real force[3] = {-mass * added[0], -mass * added[1],
                               -mass * added[2]};
        const Real *point = fluid.boundary_positions + 3 * slot;
        const Real *center = fluid.body_position + 3 * body;
        const Real arm[3] = {point[0] - center[0], point[1] - center[1],
                             point[2] - center[2]};
        const std::int64_t base = fluid.bodyForceBase(body, thread);
        for (int c = 0; c < 3; ++c)
          fluid.body_force[base + c] += force[c];
        fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
        fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
        fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
      }
    }
  });
}

} // namespace

void computeNonPressureForces(const FluidModelView &fluid,
                              const SimulationParameters &parameters,
                              Real time_step_size, Real *velocities,
                              VorticityState &vorticity_state,
                              ViscosityState &viscosity_state,
                              Real *accelerations, Real *diagnostics) {
  const int64_t n = fluid.active_count;
  applySelectedVorticity(fluid, parameters.vorticity, time_step_size,
                         velocities, vorticity_state);
  FluidModelView refined_fluid = fluid;
  refined_fluid.velocities = velocities;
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
  diagnostics[6] = static_cast<Real>(
      applySelectedViscosity(refined_fluid, parameters, time_step_size,
                             viscosity_state, accelerations));
  if (fluid.wall_hydrostatic_term)
    addWallHydrostaticPressure(refined_fluid, parameters, accelerations,
                               ParallelParticleLoop{});
  if (fluid.sim2d) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i)
      accelerations[3 * i + 2] = Real{0};
  }
}

void computeNonPressureForcesReplay(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real time_step_size, Real *velocities,
                                    const VorticityStateView &vorticity_state,
                                    const ViscosityStateView &viscosity_state,
                                    Real *accelerations, Real *diagnostics) {
  applySelectedVorticityReplay(fluid, parameters.vorticity, time_step_size,
                               velocities, vorticity_state);
  FluidModelView refined_fluid = fluid;
  refined_fluid.velocities = velocities;
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    initializeAcceleration(fluid, parameters, particle, accelerations);
  }
  diagnostics[6] = static_cast<Real>(
      applySelectedViscosityReplay(refined_fluid, parameters, time_step_size,
                                   viscosity_state, accelerations));
  addWallHydrostaticPressure(refined_fluid, parameters, accelerations,
                             DifferentiableParticleLoop{});
  if (fluid.sim2d) {
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      accelerations[3 * particle + 2] = Real{0};
    }
  }
}

void updateTimeStepSizeCFL(const Real *velocities, const Real *accelerations,
                           const bool *active, int64_t active_count,
                           Real maximum_boundary_velocity_squared, Real dt,
                           const SimulationParameters &parameters, Real *dt_out,
                           Real *diagnostics) {
  Real max_v2 = std::max(Real{1.0e-9}, maximum_boundary_velocity_squared);
#pragma omp parallel for reduction(max : max_v2) schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    if (!active[i])
      continue;
    const Real vx = velocities[3 * i + 0] + dt * accelerations[3 * i + 0];
    const Real vy = velocities[3 * i + 1] + dt * accelerations[3 * i + 1];
    const Real vz = velocities[3 * i + 2] + dt * accelerations[3 * i + 2];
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
void copyFieldReplay(const T *source, T *destination, std::int64_t count) {
  if (source == destination)
    return;
  for (std::int64_t index = 0; index < count; ++index) {
    destination[index] = source[index];
  }
}

} // namespace

void integrate(const Real *positions, const Real *velocities,
               const Real *densities, const Real *volumes, const bool *active,
               int64_t capacity, int64_t active_count, Real dt,
               Real *positions_out, Real *velocities_out, Real *densities_out,
               Real *volumes_out, bool *active_out, Real *diagnostics,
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
  copyParticleField(active, active_out, capacity);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    integrateParticle(positions, velocities, active, i, dt, positions_out,
                      velocities_out, sim2d);
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

void integrateReplay(const Real *positions, const Real *velocities,
                     const Real *densities, const Real *volumes,
                     const bool *active, int64_t capacity, int64_t active_count,
                     Real dt, Real *positions_out, Real *velocities_out,
                     Real *densities_out, Real *volumes_out, bool *active_out,
                     Real *diagnostics, bool sim2d) {
  copyFieldReplay(positions, positions_out, 3 * capacity);
  copyFieldReplay(velocities, velocities_out, 3 * capacity);
  copyFieldReplay(densities, densities_out, capacity);
  copyFieldReplay(volumes, volumes_out, capacity);
  copyFieldReplay(active, active_out, capacity);
  for (std::int64_t particle = 0; particle < active_count; ++particle) {
    integrateParticle(positions, velocities, active, particle, dt,
                      positions_out, velocities_out, sim2d);
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

} // namespace hagelslag
