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
struct Prof_div {
  double busy[64] = {};
  long calls[64] = {};
  ~Prof_div() {
    if (!std::getenv("HAGELSLAG_THREAD_PROFILE")) return;
    int n = 0; double total = 0, mx = 0;
    for (int i = 0; i < 64; ++i) if (calls[i]) { ++n; total += busy[i]; if (busy[i] > mx) mx = busy[i]; }
    if (n == 0) return;
    const double mean = total / n;
    std::fprintf(stderr, "[div] threads=%d  mean=%.3f max=%.3f  imbalance=%.3f -> %.1f%% waiting\n",
                 n, mean, mx, mx/mean, 100.0*(1.0-mean/mx));
    for (int i = 0; i < n; ++i) std::fprintf(stderr, "    t%-2d %7.3f s\n", i, busy[i]);
  }
};
Prof_div g_prof_div;
}

namespace hagelslag {
namespace {

// A particle with too few neighbours sits on a free surface, where the density
// estimate is truncated and meaningless; SPlisHSPlasH drops it from the
// divergence constraint (TimeStepDFSPH.cpp:428/434 and 683/688). A closed
// domain has no free surface to detect, and the test would misfire on
// near-wall particles, whose missing fluid neighbours are made up by the
// boundary rather than by empty space.
inline bool surfaceDeficient(const FluidModelView &fluid, bool free_surface,
                             const Real *neighbor_counts,
                             std::int64_t particle) {
  return free_surface &&
         neighbor_counts[particle] < (fluid.sim2d ? Real{7} : Real{20});
}

Real updateDivergenceMultiplier(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, Real relaxation, bool free_surface,
    const Real *neighbor_counts, const Real *density_change,
    const Real *pressure_acceleration, std::int64_t particle, Real *pressure) {
  const Real pressure_operator = dfsph_detail::computePressureOperator(
      fluid, pressure_acceleration, particle);
  const Real difference =
      -density_change[particle] - time_step_size * pressure_operator;
  const Real updated =
      pressure[particle] -
      relaxation * difference * data.factors[particle] / time_step_size;
  pressure[particle] = free_surface ? std::max(updated, Real{0}) : updated;
  if (!fluid.active[particle] ||
      surfaceDeficient(fluid, free_surface, neighbor_counts, particle)) {
    return Real{0};
  }
  return free_surface ? -fluid.density0 * std::min(difference, Real{0})
                      : fluid.density0 * std::fabs(difference);
}

void initializeDivergenceMultiplier(const FluidModelView &fluid,
                                    const SimulationDataDFSPHView &data,
                                    Real time_step_size,
                                    const DFSPHProjectionParameters &parameters,
                                    const Real *neighbor_counts,
                                    std::int64_t particle, Real *pressure) {
  const bool valid = fluid.active[particle] &&
                     !surfaceDeficient(fluid, parameters.free_surface,
                                       neighbor_counts, particle);
  const Real raw = data.predicted_density[particle];
  const Real density_change =
      !valid ? Real{0}
             : (parameters.free_surface ? std::max(raw, Real{0}) : raw);
  data.predicted_density[particle] = density_change;
  pressure[particle] =
      parameters.warmstart && density_change > Real{0}
          ? Real{0.5} * std::min(data.pressure_rho2_v[particle], Real{0.5}) /
                time_step_size
          : density_change * data.factors[particle] / time_step_size;
}

void initializeDivergenceSolveReplay(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, Real *pressure) {
  dfsph_detail::computeDensityChangeReplay(fluid, fluid.velocities,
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
  const Real maximum_error = parameters.maximum_error_percent * Real{0.01} *
                             fluid.density0 / time_step_size;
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
      initializeDivergenceMultiplier(
          fluid, data, time_step_size, parameters, neighbor_counts, particle,
          divergence_multipliers);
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
            fluid, divergence_multipliers, data.pressure_acceleration,
            particle);
      }
      g_prof_div.busy[omp_get_thread_num()] += omp_get_wtime() - pt0;
      g_prof_div.calls[omp_get_thread_num()] += 1;
#pragma omp barrier
      const double pt1 = omp_get_wtime();
      double local_error_sum = 0.0;
      std::int64_t local_error_count = 0;
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle) {
        const Real particle_error = updateDivergenceMultiplier(
            fluid, data, time_step_size, parameters.relaxation,
            parameters.free_surface, neighbor_counts, data.predicted_density,
            data.pressure_acceleration, particle, divergence_multipliers);
        if (fluid.active[particle]) {
          local_error_sum += static_cast<double>(particle_error);
          ++local_error_count;
        }
      }
      g_prof_div.busy[omp_get_thread_num()] += omp_get_wtime() - pt1;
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
                                      time_step_size, velocities,
                                      divergence_multipliers);
  diagnostics[4] = static_cast<Real>(iterations);
  diagnostics[5] = average_error;
}

void divergenceSolveReplayImpl(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, std::int64_t iteration_count,
    Real *velocities, Real *divergence_multipliers) {
  initializeDivergenceSolveReplay(fluid, data, time_step_size, parameters,
                                  neighbor_counts, divergence_multipliers);
  for (std::int64_t iteration = 0; iteration < iteration_count; ++iteration) {
    dfsph_detail::prepareProjectionIterationReplay(
        fluid, divergence_multipliers, data.pressure_acceleration);
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      updateDivergenceMultiplier(
          fluid, data, time_step_size, parameters.relaxation,
          parameters.free_surface, neighbor_counts, data.predicted_density,
          data.pressure_acceleration, particle, divergence_multipliers);
    }
  }
  dfsph_detail::finishProjectionSolveReplay(
      fluid, data, time_step_size, time_step_size, velocities,
      divergence_multipliers);
}

void TimeStepDFSPH::divergenceSolveDifferentiableReplay(
    const FluidModelView &fluid, const SimulationDataDFSPHView &data,
    Real time_step_size, const DFSPHProjectionParameters &parameters,
    const Real *neighbor_counts, std::int64_t iteration_count, Real *velocities,
    Real *divergence_multipliers) {
  divergenceSolveReplayImpl(
      fluid, data, time_step_size, parameters, neighbor_counts,
      iteration_count, velocities, divergence_multipliers);
}

} // namespace hagelslag
