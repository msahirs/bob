#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_projection_dfsph.h"
#include "hagelslag/solvers/sph/_parallel.h"

// ---- TEMPORARY per-thread profiling ----
#include <cstdio>
#include <cstdlib>
#include <omp.h>
namespace {
struct Prof_press {
  double busy[64] = {};
  long calls[64] = {};
  ~Prof_press() {
    if (!std::getenv("HAGELSLAG_THREAD_PROFILE")) return;
    int n = 0; double total = 0, mx = 0;
    for (int i = 0; i < 64; ++i) if (calls[i]) { ++n; total += busy[i]; if (busy[i] > mx) mx = busy[i]; }
    if (n == 0) return;
    const double mean = total / n;
    std::fprintf(stderr, "[press] threads=%d  mean=%.3f max=%.3f  imbalance=%.3f -> %.1f%% waiting\n",
                 n, mean, mx, mx/mean, 100.0*(1.0-mean/mx));
    for (int i = 0; i < n; ++i) std::fprintf(stderr, "    t%-2d %7.3f s\n", i, busy[i]);
  }
};
Prof_press g_prof_press;
}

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
    for (std::int64_t particle = range.begin; particle < range.end; ++particle) {
      data.predicted_density[particle] =
          dfsph_detail::computeDensityChangeForParticle(
              fluid, fluid.velocities, particle);
      initializePressureMultiplier(fluid, data, time_step_size, parameters,
                                   particle, pressure_multipliers);
    }
#pragma omp barrier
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
      const double pt0 = omp_get_wtime();
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        dfsph_detail::computeProjectionAccelerationForParticle(
            fluid, pressure_multipliers, data.pressure_acceleration, particle);
      }
      g_prof_press.busy[omp_get_thread_num()] += omp_get_wtime() - pt0;
      g_prof_press.calls[omp_get_thread_num()] += 1;
#pragma omp barrier
      const double pt1 = omp_get_wtime();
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
      g_prof_press.busy[omp_get_thread_num()] += omp_get_wtime() - pt1;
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
