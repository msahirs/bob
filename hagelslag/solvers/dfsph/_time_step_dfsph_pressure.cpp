#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_projection_dfsph.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

Real updatePressureMultiplier(const FluidModelView &fluid,
                              const SimulationDataDFSPHView &data,
                              Real time_step_size, Real relaxation,
                              bool free_surface, const Real *predicted_density,
                              const Real *pressure_acceleration,
                              std::int64_t particle, Real *pressure) {
  const Real pressure_operator = dfsph_detail::computePressureOperator(
      fluid, pressure_acceleration, particle);
  const Real difference = Real{1} - predicted_density[particle] -
                          time_step_size * time_step_size * pressure_operator;
  const Real updated =
      pressure[particle] - relaxation * difference * data.factors[particle] /
                               (time_step_size * time_step_size);
  // With a free surface the constraint is one-sided, so the multiplier is
  // clamped and only compression is an error. In a closed domain both signs
  // are real: tension is what fills a rarefying corner, and it has to be
  // counted or the solve exits believing it has converged.
  pressure[particle] = free_surface ? std::max(updated, Real{0}) : updated;
  if (!fluid.active[particle])
    return Real{0};
  return free_surface ? -fluid.density0 * std::min(difference, Real{0})
                      : fluid.density0 * std::fabs(difference);
}

void initializePressureMultiplier(const FluidModelView &fluid,
                                  const SimulationDataDFSPHView &data,
                                  Real time_step_size,
                                  const DFSPHProjectionParameters &parameters,
                                  std::int64_t particle, Real *pressure) {
  data.predicted_density[particle] =
      fluid.densities[particle] / fluid.density0 +
      time_step_size * data.predicted_density[particle];
  const Real deviation = data.predicted_density[particle] - Real{1};
  const Real source = parameters.free_surface ? std::max(deviation, Real{0})
                                              : deviation;
  pressure[particle] =
      parameters.warmstart && deviation > Real{0}
          ? Real{0.5} * std::min(data.pressure_rho2[particle], Real{0.00025}) /
                (time_step_size * time_step_size)
          : source * data.factors[particle] /
                (time_step_size * time_step_size);
}

void initializePressureSolve(const FluidModelView &fluid,
                             const SimulationDataDFSPHView &data,
                             Real time_step_size,
                             const DFSPHProjectionParameters &parameters,
                             Real *pressure) {
  dfsph_detail::computeDensityChange(fluid, fluid.velocities,
                                     data.predicted_density);
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    initializePressureMultiplier(fluid, data, time_step_size, parameters,
                                 particle, pressure);
  }
}

void initializePressureSolveReplay(const FluidModelView &fluid,
                                   const SimulationDataDFSPHView &data,
                                   Real time_step_size,
                                   const DFSPHProjectionParameters &parameters,
                                   Real *pressure) {
  dfsph_detail::computeDensityChangeReplay(fluid, fluid.velocities,
                                           data.predicted_density);
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    initializePressureMultiplier(fluid, data, time_step_size, parameters,
                                 particle, pressure);
  }
}

} // namespace

void TimeStepDFSPH::pressureSolve(const FluidModelView &fluid,
                                  const SimulationDataDFSPHView &data,
                                  Real time_step_size,
                                  const DFSPHProjectionParameters &parameters,
                                  Real *velocities, Real *pressure_multipliers,
                                  Real *diagnostics) {
  initializePressureSolve(fluid, data, time_step_size, parameters,
                          pressure_multipliers);
  const Real maximum_error =
      parameters.maximum_error_percent * Real{0.01} * fluid.density0;
  std::int64_t iterations = 0;
  Real average_error = std::numeric_limits<Real>::infinity();
  double error_sum = 0.0;
  std::int64_t error_count = 0;
  bool continue_solve = true;
#pragma omp parallel shared(error_sum, error_count, average_error, iterations,  \
                                continue_solve)
  {
    const ParticleRange range = neighborBalancedParticleRange(
        fluid.neighborhood, fluid.active_count);
    while (true) {
#pragma omp single
      {
        continue_solve =
            (iterations < parameters.minimum_iterations ||
             average_error > maximum_error) &&
            iterations < parameters.maximum_iterations;
        error_sum = 0.0;
        error_count = 0;
      }
      if (!continue_solve)
        break;
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        dfsph_detail::computeProjectionAccelerationForParticle(
            fluid, pressure_multipliers, data.pressure_acceleration, particle);
      }
#pragma omp barrier
      double local_error_sum = 0.0;
      std::int64_t local_error_count = 0;
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        const Real particle_error = updatePressureMultiplier(
            fluid, data, time_step_size, parameters.relaxation,
            parameters.free_surface, data.predicted_density,
            data.pressure_acceleration, particle, pressure_multipliers);
        if (fluid.active[particle]) {
          local_error_sum += static_cast<double>(particle_error);
          ++local_error_count;
        }
      }
#pragma omp atomic update
      error_sum += local_error_sum;
#pragma omp atomic update
      error_count += local_error_count;
#pragma omp barrier
#pragma omp single
      {
        average_error = static_cast<Real>(
            error_sum /
            static_cast<double>(std::max<std::int64_t>(error_count, 1)));
        ++iterations;
      }
    }
  }
  dfsph_detail::finishProjectionSolve(fluid, data, time_step_size,
                                      time_step_size * time_step_size,
                                      velocities, pressure_multipliers);
  diagnostics[8] = static_cast<Real>(iterations);
  diagnostics[9] = average_error;
}

void pressureSolveReplayImpl(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    std::int64_t iteration_count, Real *velocities,
    Real *pressure_multipliers) {
  initializePressureSolveReplay(fluid, data, time_step_size, parameters,
                                pressure_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    dfsph_detail::prepareProjectionIterationReplay(
        fluid, pressure_multipliers, data.pressure_acceleration);
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      updatePressureMultiplier(
          fluid, data, time_step_size, parameters.relaxation,
          parameters.free_surface, data.predicted_density,
          data.pressure_acceleration, particle, pressure_multipliers);
    }
  }
  dfsph_detail::finishProjectionSolveReplay(
      fluid, data, time_step_size, time_step_size * time_step_size, velocities,
      pressure_multipliers);
}

void TimeStepDFSPH::pressureSolveDifferentiableReplay(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    std::int64_t iteration_count, Real *velocities,
    Real *pressure_multipliers) {
  pressureSolveReplayImpl(
      fluid, data, time_step_size, parameters, iteration_count, velocities,
      pressure_multipliers);
}

} // namespace hagelslag
