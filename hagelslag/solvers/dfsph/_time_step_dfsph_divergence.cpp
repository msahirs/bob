#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_projection_dfsph.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

Real updateDivergenceMultiplier(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, Real relaxation, const Real *neighbor_counts,
    const Real *density_change, const Real *pressure_acceleration,
    bool dynamic_boundary, std::int64_t particle, Real *pressure) {
  const Real pressure_operator = dfsph_detail::computePressureOperator(
      fluid, pressure_acceleration,
      dynamic_boundary ? data.body_linear_acceleration : nullptr,
      dynamic_boundary ? data.body_angular_acceleration : nullptr, particle);
  const Real difference =
      -density_change[particle] - time_step_size * pressure_operator;
  pressure[particle] =
      std::max(pressure[particle] - relaxation * difference *
                                        data.factors[particle] / time_step_size,
               Real{0});
  if (!fluid.active[particle] ||
      neighbor_counts[particle] < (fluid.sim2d ? Real{7} : Real{20})) {
    return Real{0};
  }
  return -fluid.density0 * std::min(difference, Real{0});
}

void initializeDivergenceMultiplier(const FluidModelView &fluid,
                                    const SimulationDataDFSPHView &data,
                                    Real time_step_size,
                                    const DFSPHProjectionParameters &parameters,
                                    const Real *neighbor_counts,
                                    std::int64_t particle, Real *pressure) {
  const Real minimum_neighbors = fluid.sim2d ? Real{7} : Real{20};
  const bool valid =
      fluid.active[particle] && neighbor_counts[particle] >= minimum_neighbors;
  const Real density_change =
      valid ? std::max(data.predicted_density[particle], Real{0}) : Real{0};
  data.predicted_density[particle] = density_change;
  pressure[particle] =
      parameters.warmstart && density_change > Real{0}
          ? Real{0.5} * std::min(data.pressure_rho2_v[particle], Real{0.5}) /
                time_step_size
          : density_change * data.factors[particle] / time_step_size;
}

void initializeDivergenceSolve(const FluidModelView &fluid,
                               const SimulationDataDFSPHView &data,
                               Real time_step_size,
                               const DFSPHProjectionParameters &parameters,
                               const Real *neighbor_counts, Real *pressure) {
  dfsph_detail::computeDensityChange(fluid, fluid.velocities,
                                     data.predicted_density);
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    initializeDivergenceMultiplier(fluid, data, time_step_size, parameters,
                                   neighbor_counts, particle, pressure);
  }
}

void initializeDivergenceSolveSerial(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, Real *pressure) {
  dfsph_detail::computeDensityChangeSerial(fluid, fluid.velocities,
                                           data.predicted_density);
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    initializeDivergenceMultiplier(fluid, data, time_step_size, parameters,
                                   neighbor_counts, particle, pressure);
  }
}

} // namespace

void TimeStepDFSPH::divergenceSolve(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, Real *velocities, Real *divergence_multipliers,
    Real *diagnostics) {
  initializeDivergenceSolve(fluid, data, time_step_size, parameters,
                            neighbor_counts, divergence_multipliers);
  const Real maximum_error = parameters.maximum_error_percent * Real{0.01} *
                             fluid.density0 / time_step_size;
  std::int64_t iterations = 0;
  Real average_error = std::numeric_limits<Real>::infinity();
  while ((iterations < parameters.minimum_iterations ||
          average_error > maximum_error) &&
         iterations < parameters.maximum_iterations) {
    const bool dynamic_boundary = dfsph_detail::prepareProjectionIteration(
        fluid, data, divergence_multipliers, data.pressure_acceleration);
    double error_sum = 0.0;
    std::int64_t error_count = 0;
#pragma omp parallel reduction(+ : error_sum, error_count)
    {
      const ParticleRange range = neighborBalancedParticleRange(
          fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        const Real particle_error = updateDivergenceMultiplier(
            fluid, data, time_step_size, parameters.relaxation,
            neighbor_counts, data.predicted_density,
            data.pressure_acceleration, dynamic_boundary, particle,
            divergence_multipliers);
        if (fluid.active[particle]) {
          error_sum += static_cast<double>(particle_error);
          ++error_count;
        }
      }
    }
    average_error =
        static_cast<Real>(
            error_sum /
            static_cast<double>(std::max<std::int64_t>(error_count, 1)));
    ++iterations;
  }
  dfsph_detail::finishProjectionSolve(fluid, data, time_step_size,
                                      time_step_size, velocities,
                                      divergence_multipliers);
  diagnostics[4] = static_cast<Real>(iterations);
  diagnostics[5] = average_error;
}

void TimeStepDFSPH::divergenceSolveFixedIterations(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, std::int64_t iteration_count, Real *velocities,
    Real *divergence_multipliers) {
  initializeDivergenceSolve(fluid, data, time_step_size, parameters,
                            neighbor_counts, divergence_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    const bool dynamic_boundary = dfsph_detail::prepareProjectionIteration(
        fluid, data, divergence_multipliers, data.pressure_acceleration);
#pragma omp parallel
    {
      const ParticleRange range = neighborBalancedParticleRange(
          fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        updateDivergenceMultiplier(
            fluid, data, time_step_size, parameters.relaxation,
            neighbor_counts, data.predicted_density,
            data.pressure_acceleration, dynamic_boundary, particle,
            divergence_multipliers);
      }
    }
  }
  dfsph_detail::finishProjectionSolve(fluid, data, time_step_size,
                                      time_step_size, velocities,
                                      divergence_multipliers);
}

void TimeStepDFSPH::divergenceSolveFixedIterationsSerial(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, std::int64_t iteration_count, Real *velocities,
    Real *divergence_multipliers) {
  initializeDivergenceSolveSerial(fluid, data, time_step_size, parameters,
                                  neighbor_counts, divergence_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    const bool dynamic_boundary =
        dfsph_detail::prepareProjectionIterationSerial(fluid, data,
                                                       divergence_multipliers);
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      updateDivergenceMultiplier(
          fluid, data, time_step_size, parameters.relaxation, neighbor_counts,
          data.predicted_density, data.pressure_acceleration, dynamic_boundary,
          particle, divergence_multipliers);
    }
  }
  dfsph_detail::finishProjectionSolveSerial(fluid, data, time_step_size,
                                            time_step_size, velocities,
                                            divergence_multipliers);
}

} // namespace hagelslag
