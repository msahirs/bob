#include "hagelslag/solvers/sph/_time_step.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/forces/viscosity/_viscosity.h"

// OMP loop schedule for the per-particle neighbor-gather kernels. static wins on
// this workload: with Z-order-sorted particles the chunks are already balanced,
// and static keeps each thread on a contiguous particle range (better cache
// locality) with no per-chunk dispatch overhead. Benchmarked static > guided >
// dynamic at 1/2/4/8 threads on a 1M-particle case. Overridable at build time,
// e.g. -DHAGELSLAG_GATHER_SCHEDULE='guided'.
#ifndef HAGELSLAG_GATHER_SCHEDULE
#define HAGELSLAG_GATHER_SCHEDULE static
#endif
#define HAGELSLAG_STR2(x) #x
#define HAGELSLAG_STR(x) HAGELSLAG_STR2(x)
#define HAGELSLAG_GATHER_FOR _Pragma(HAGELSLAG_STR(omp for schedule(HAGELSLAG_GATHER_SCHEDULE)))
#define HAGELSLAG_GATHER_PARALLEL_FOR _Pragma(HAGELSLAG_STR(omp parallel for schedule(HAGELSLAG_GATHER_SCHEDULE)))

namespace hagelslag {
namespace {

void ParallelExclusiveScan(const int64_t* counts, int64_t n, int64_t* offsets) {
  if (n <= 0) {
    if (n == 0) offsets[0] = 0;
    return;
  }
  const int max_threads = std::max(1, omp_get_max_threads());
  const int num_chunks = static_cast<int>(std::min<int64_t>(max_threads, n));
  const int64_t chunk_size = (n + num_chunks - 1) / num_chunks;
  std::vector<int64_t> block_sum(static_cast<size_t>(num_chunks), 0);
  #pragma omp parallel for schedule(static) num_threads(num_chunks)
  for (int c = 0; c < num_chunks; ++c) {
    const int64_t begin = static_cast<int64_t>(c) * chunk_size;
    const int64_t end = std::min(begin + chunk_size, n);
    int64_t sum = 0;
    for (int64_t i = begin; i < end; ++i) sum += counts[i];
    block_sum[static_cast<size_t>(c)] = sum;
  }
  int64_t running = 0;
  for (int c = 0; c < num_chunks; ++c) {
    const int64_t sum = block_sum[static_cast<size_t>(c)];
    block_sum[static_cast<size_t>(c)] = running;
    running += sum;
  }
  #pragma omp parallel for schedule(static) num_threads(num_chunks)
  for (int c = 0; c < num_chunks; ++c) {
    const int64_t begin = static_cast<int64_t>(c) * chunk_size;
    const int64_t end = std::min(begin + chunk_size, n);
    int64_t offset = block_sum[static_cast<size_t>(c)];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t count = counts[i];
      offsets[i] = offset;
      offset += count;
    }
  }
  offsets[n] = running;
}

}  // namespace

void ComputeDensityAndNeighborhoodData(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    Real* densities,
    Real* gradient_norm_sums,
    Real* neighbor_counts,
    Real* boundary_kernel_sums,
    Real* v_gradW,
    int64_t* v_gradW_offsets,
    unsigned int* neighbor_ids) {
  const int64_t n = fluid.active_count;
  const Real w0 = CubicKernel(Real{0.0}, fluid.support_radius, fluid.sim2d);
  std::vector<int64_t> neighbor_row_counts(static_cast<size_t>(n));
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    neighbor_row_counts[static_cast<size_t>(i)] = static_cast<int64_t>(
        ps.neighbor_list(0, static_cast<unsigned int>(i)).size());
  }
  ParallelExclusiveScan(neighbor_row_counts.data(), n, v_gradW_offsets);
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real rho_sum = fluid.active[i] ? fluid.volumes[i] * w0 : Real{0.0};
    Real grad_i[3] = {Real{0.0}, Real{0.0}, Real{0.0}};
    Real sum_grad_sq = Real{0.0};
    Real boundary_kernel_sum = Real{0.0};
    Real count = Real{0.0};
    {
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      const bool active_i = fluid.active[i];
      Real* vg_row = v_gradW + 3 * v_gradW_offsets[i];
      unsigned int* ids_row = neighbor_ids + v_gradW_offsets[i];
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const unsigned int j_u = neighbors[k];
        const int64_t j = static_cast<int64_t>(j_u);
        ids_row[k] = j_u;
        if (!active_i || j < 0 || j >= n || !fluid.active[j]) {
          Real* vg = vg_row + 3 * k;
          vg[0] = vg[1] = vg[2] = Real{0};
          continue;
        }
        Real dx[3], grad[3];
        Displacement(fluid.positions, i, j, dx);
        rho_sum += fluid.volumes[j] * CubicKernelAndGrad(dx, fluid.support_radius, grad, fluid.sim2d);
        Real* vg = vg_row + 3 * k;
        vg[0] = fluid.volumes[j] * grad[0];
        vg[1] = fluid.volumes[j] * grad[1];
        vg[2] = fluid.volumes[j] * grad[2];
        sum_grad_sq += vg[0] * vg[0] + vg[1] * vg[1] + vg[2] * vg[2];
        grad_i[0] += vg[0];
        grad_i[1] += vg[1];
        grad_i[2] += vg[2];
        count += Real{1.0};
      }
    }
    if (fluid.active[i]) {
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t /*body*/) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          const Real weighted_kernel =
              fluid.boundary_volumes[j] * CubicKernelAndGrad(dx, fluid.support_radius, grad, fluid.sim2d);
          rho_sum += weighted_kernel;
          boundary_kernel_sum += weighted_kernel;
          grad_i[0] += fluid.boundary_volumes[j] * grad[0];
          grad_i[1] += fluid.boundary_volumes[j] * grad[1];
          grad_i[2] += fluid.boundary_volumes[j] * grad[2];
          count += Real{1.0};
      });
    }
    sum_grad_sq += grad_i[0] * grad_i[0] + grad_i[1] * grad_i[1] + grad_i[2] * grad_i[2];
    densities[i] = fluid.active[i] ? fluid.density0 * rho_sum : fluid.density0;
    // Equation (8): reject an ill-conditioned alpha denominator. This is the
    // m_eps=1e-5 clamp used by the supplied SPlisHSPlasH implementation.
    gradient_norm_sums[i] = sum_grad_sq;
    neighbor_counts[i] = count;
    boundary_kernel_sums[i] = boundary_kernel_sum;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) {
    densities[i] = fluid.density0;
    gradient_norm_sums[i] = Real{0.0};
    neighbor_counts[i] = Real{0.0};
    boundary_kernel_sums[i] = Real{0.0};
  }
}

void ComputeNonPressureForces(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    const SolverConfig& config,
    Real* accelerations,
    Real* diagnostics) {
  const int64_t n = fluid.active_count;
  // Reset accelerations: gravity for active particles, zero otherwise (mirrors
  // SPlisHSPlasH clearAccelerations). Then the selected non-pressure force
  // modules accumulate onto it (currently viscosity; add drag/vorticity/... the
  // same way).
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const bool a = fluid.active[i];
    accelerations[3 * i + 0] = a ? config.gravity[0] : Real{0.0};
    accelerations[3 * i + 1] = a ? config.gravity[1] : Real{0.0};
    accelerations[3 * i + 2] = (a && !fluid.sim2d) ? config.gravity[2] : Real{0.0};
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) {
    accelerations[3 * i + 0] = Real{0.0};
    accelerations[3 * i + 1] = Real{0.0};
    accelerations[3 * i + 2] = Real{0.0};
  }
  ApplyViscosity(config.viscosity_method, fluid, ps, config, accelerations);
  if (fluid.sim2d) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) accelerations[3 * i + 2] = Real{0};
  }
  diagnostics[6] = Real{1.0};
}

void UpdateTimeStepCFL(
    const Real* velocities,
    const Real* accelerations,
    const bool* active,
    int64_t active_count,
    const Real* body_velocities,
    const Real* body_angular_velocities,
    const bool* body_dynamic,
    const Real* body_max_distance,
    int64_t body_count,
    Real dt,
    const SolverConfig& config,
    Real* dt_out,
    Real* diagnostics) {
  Real max_v2 = Real{1.0e-9};
  #pragma omp parallel for reduction(max:max_v2) schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    if (!active[i]) continue;
    const Real vx = velocities[3 * i + 0] + dt * accelerations[3 * i + 0];
    const Real vy = velocities[3 * i + 1] + dt * accelerations[3 * i + 1];
    const Real vz = velocities[3 * i + 2] + dt * accelerations[3 * i + 2];
    max_v2 = std::max(max_v2, vx * vx + vy * vy + vz * vz);
  }
  // SPlisHSPlasH includes moving Bender boundaries in its CFL limit.  Its
  // volume-map path represents the maximum point velocity as v + omega x
  // (max_distance, 0, 0); mirror that convention for every dynamic body.
  #pragma omp parallel for reduction(max:max_v2) schedule(static)
  for (int64_t b = 0; b < body_count; ++b) {
    if (!body_dynamic[b]) continue;
    const Real radius = body_max_distance[b];
    const Real vx = body_velocities[3 * b + 0];
    const Real vy = body_velocities[3 * b + 1] + body_angular_velocities[3 * b + 2] * radius;
    const Real vz = body_velocities[3 * b + 2] - body_angular_velocities[3 * b + 1] * radius;
    max_v2 = std::max(max_v2, vx * vx + vy * vy + vz * vz);
  }
  Real next = config.cfl_factor * Real{0.4} * config.particle_diameter / std::sqrt(max_v2);
  next = std::min(config.dt_max, std::max(config.dt_min, next));
  dt_out[0] = next;
  diagnostics[7] = std::sqrt(max_v2);
}

void Integrate(
    const Real* positions,
    const Real* velocities,
    const Real* densities,
    const Real* volumes,
    const Real* method_state_a,
    const Real* method_state_b,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    Real dt,
    Real* positions_out,
    Real* velocities_out,
    Real* densities_out,
    Real* volumes_out,
    Real* method_state_a_out,
    Real* method_state_b_out,
    bool* active_out,
    Real* diagnostics,
    bool sim2d) {
  // positions/velocities (and the other buffers below) may alias their _out
  // counterparts (XLA input_output_aliases). Copy3/Copy1 skip same-buffer
  // copies; the integration loop below reads each particle's own inputs into
  // locals before writing its output, so it is correct under aliasing
  // regardless of that skip -- unlike a direct positions_out[i] =
  // positions[i] + ... expression, which would silently depend on the loop
  // never reading data another iteration already overwrote.
  Copy3(positions, positions_out, capacity);
  Copy3(velocities, velocities_out, capacity);
  Copy1(densities, densities_out, capacity);
  Copy1(volumes, volumes_out, capacity);
  Copy1(method_state_a, method_state_a_out, capacity);
  Copy1(method_state_b, method_state_b_out, capacity);
  Copy1(active, active_out, capacity);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    if (!active[i]) continue;
    const Real px = positions[3 * i + 0];
    const Real py = positions[3 * i + 1];
    const Real pz = positions[3 * i + 2];
    const Real vx = velocities[3 * i + 0];
    const Real vy = velocities[3 * i + 1];
    const Real vz = velocities[3 * i + 2];
    positions_out[3 * i + 0] = px + dt * vx;
    positions_out[3 * i + 1] = py + dt * vy;
    positions_out[3 * i + 2] = sim2d ? Real{0} : pz + dt * vz;
    if (sim2d) velocities_out[3 * i + 2] = Real{0};
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

}  // namespace hagelslag
