#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_projection_dfsph.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

Real updatePressureMultiplier(const FluidModelView &fluid,
                              const SimulationDataDFSPHView &data,
                              Real time_step_size, Real relaxation,
                              const Real *predicted_density,
                              const Real *pressure_acceleration,
                              bool dynamic_boundary, std::int64_t particle,
                              Real *pressure) {
  const Real pressure_operator = dfsph_detail::computePressureOperator(
      fluid, pressure_acceleration,
      dynamic_boundary ? data.body_linear_acceleration : nullptr,
      dynamic_boundary ? data.body_angular_acceleration : nullptr, particle);
  const Real difference = Real{1} - predicted_density[particle] -
                          time_step_size * time_step_size * pressure_operator;
  pressure[particle] = std::max(
      pressure[particle] - relaxation * difference * data.factors[particle] /
                               (time_step_size * time_step_size),
      Real{0});
  return fluid.active[particle]
             ? -fluid.density0 * std::min(difference, Real{0})
             : Real{0};
}

void initializePressureMultiplier(const FluidModelView &fluid,
                                  const SimulationDataDFSPHView &data,
                                  Real time_step_size,
                                  const DFSPHProjectionParameters &parameters,
                                  std::int64_t particle, Real *pressure) {
  data.predicted_density[particle] =
      fluid.densities[particle] / fluid.density0 +
      time_step_size * data.predicted_density[particle];
  pressure[particle] =
      parameters.warmstart && data.predicted_density[particle] > Real{1}
          ? Real{0.5} * std::min(data.pressure_rho2[particle], Real{0.00025}) /
                (time_step_size * time_step_size)
          : std::max(data.predicted_density[particle] - Real{1}, Real{0}) *
                data.factors[particle] / (time_step_size * time_step_size);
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

void initializePressureSolveSerial(const FluidModelView &fluid,
                                   const SimulationDataDFSPHView &data,
                                   Real time_step_size,
                                   const DFSPHProjectionParameters &parameters,
                                   Real *pressure) {
  dfsph_detail::computeDensityChangeSerial(fluid, fluid.velocities,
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
  while ((iterations < parameters.minimum_iterations ||
          average_error > maximum_error) &&
         iterations < parameters.maximum_iterations) {
    const bool dynamic_boundary = dfsph_detail::prepareProjectionIteration(
        fluid, data, pressure_multipliers, data.pressure_acceleration);
    double error_sum = 0.0;
    std::int64_t error_count = 0;
#pragma omp parallel reduction(+ : error_sum, error_count)
    {
      const ParticleRange range = neighborBalancedParticleRange(
          fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        const Real particle_error = updatePressureMultiplier(
            fluid, data, time_step_size, parameters.relaxation,
            data.predicted_density, data.pressure_acceleration,
            dynamic_boundary, particle, pressure_multipliers);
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
                                      time_step_size * time_step_size,
                                      velocities, pressure_multipliers);
  diagnostics[8] = static_cast<Real>(iterations);
  diagnostics[9] = average_error;
}

void TimeStepDFSPH::pressureSolveFixedIterations(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    std::int64_t iteration_count, Real *velocities,
    Real *pressure_multipliers) {
  initializePressureSolve(fluid, data, time_step_size, parameters,
                          pressure_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    const bool dynamic_boundary = dfsph_detail::prepareProjectionIteration(
        fluid, data, pressure_multipliers, data.pressure_acceleration);
#pragma omp parallel
    {
      const ParticleRange range = neighborBalancedParticleRange(
          fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        updatePressureMultiplier(fluid, data, time_step_size,
                                 parameters.relaxation,
                                 data.predicted_density,
                                 data.pressure_acceleration, dynamic_boundary,
                                 particle, pressure_multipliers);
      }
    }
  }
  dfsph_detail::finishProjectionSolve(fluid, data, time_step_size,
                                      time_step_size * time_step_size,
                                      velocities, pressure_multipliers);
}

void TimeStepDFSPH::pressureSolveFixedIterationsSerial(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    std::int64_t iteration_count, Real *velocities,
    Real *pressure_multipliers) {
  initializePressureSolveSerial(fluid, data, time_step_size, parameters,
                                pressure_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    const bool dynamic_boundary =
        dfsph_detail::prepareProjectionIterationSerial(fluid, data,
                                                       pressure_multipliers);
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      updatePressureMultiplier(fluid, data, time_step_size,
                               parameters.relaxation, data.predicted_density,
                               data.pressure_acceleration, dynamic_boundary,
                               particle, pressure_multipliers);
    }
  }
  dfsph_detail::finishProjectionSolveSerial(fluid, data, time_step_size,
                                            time_step_size * time_step_size,
                                            velocities, pressure_multipliers);
}

} // namespace hagelslag
