#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_kernels.h"
#include "hagelslag/solvers/dfsph/_neighbor_iteration.h"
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

inline void Cross3(const Real* a, const Real* b, Real* out) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

inline void Mat3Vec(const Real* matrix, const Real* vector, Real* out) {
  out[0] = matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
  out[1] = matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
  out[2] = matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
}

struct DfsphScratch {
  std::vector<Real> density_change;
  std::vector<Real> density_adv;
  std::vector<Real> pressure;
  std::vector<Real> accel;
  std::vector<Real> aij;
  std::vector<Real> body_linear_accel;
  std::vector<Real> body_angular_accel;
};

thread_local DfsphScratch g_scratch;

inline DfsphScratch& Scratch(int64_t n) {
  DfsphScratch& scratch = g_scratch;
  scratch.density_change.resize(n);
  scratch.density_adv.resize(n);
  scratch.pressure.resize(n);
  scratch.accel.resize(3 * n);
  scratch.aij.resize(n);
  return scratch;
}

void ClearBodyReaction(const FluidModelView& fluid) {
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr) return;
  const int64_t count = fluid.boundary_body_count * fluid.force_thread_stride * 3;
  std::fill(fluid.body_force, fluid.body_force + count, Real{0});
  std::fill(fluid.body_torque, fluid.body_torque + count, Real{0});
}

void ComputeTrialBodyAcceleration(const FluidModelView& fluid, DfsphScratch& scratch) {
  const int64_t body_count = fluid.boundary_body_count;
  scratch.body_linear_accel.assign(static_cast<size_t>(body_count) * 3, Real{0});
  scratch.body_angular_accel.assign(static_cast<size_t>(body_count) * 3, Real{0});
  if (fluid.body_force == nullptr || fluid.body_inv_mass == nullptr ||
      fluid.body_world_inertia_inverse == nullptr || fluid.body_dynamic == nullptr) return;
  // Every Jacobi iteration of the divergence/pressure solve calls this. With no
  // dynamic rigid body (the common pure-fluid or static-boundary-only case),
  // the loop below is a no-op for every b, but the parallel region's fork/join
  // still costs a full thread-team wake/sleep for zero work. Skip the launch
  // entirely when nothing is dynamic; this is a pure early-out and changes no
  // result when a dynamic body is present.
  bool any_dynamic = false;
  for (int64_t b = 0; b < body_count; ++b) {
    if (fluid.body_dynamic[b]) { any_dynamic = true; break; }
  }
  if (!any_dynamic) return;
  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < body_count; ++b) {
    if (!fluid.body_dynamic[b]) continue;
    Real force[3] = {0, 0, 0};
    Real torque[3] = {0, 0, 0};
    for (int64_t t = 0; t < fluid.force_thread_stride; ++t) {
      const int64_t base = 3 * (b * fluid.force_thread_stride + t);
      for (int c = 0; c < 3; ++c) {
        force[c] += fluid.body_force[base + c];
        torque[c] += fluid.body_torque[base + c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      scratch.body_linear_accel[3 * b + c] = fluid.body_inv_mass[b] * force[c];
    }
    Mat3Vec(fluid.body_world_inertia_inverse + 9 * b, torque,
            scratch.body_angular_accel.data() + 3 * b);
  }
}


// Computes the pressure acceleration for every fluid particle. When
// apply_boundary_forces is true and fluid.body_force/body_torque are provided,
// the reaction force -m_i*a_boundary is accumulated onto each dynamic rigid
// body at the boundary contact point (mirrors SPlisHSPlasH addForce in
// TimeStepDFSPH::computePressureAccel with applyBoundaryForces=true).
void ComputePressureAccel(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    const Real* pressure,
    Real* accel,
    bool apply_boundary_forces = false) {
  const int64_t n = fluid.active_count;
  const bool accumulate_forces =
      apply_boundary_forces && fluid.body_force != nullptr && fluid.body_torque != nullptr;
  #pragma omp parallel
  {
    #ifdef _OPENMP
    const int tid = omp_get_thread_num();
    #else
    const int tid = 0;
    #endif
    HAGELSLAG_GATHER_FOR
    for (int64_t i = 0; i < n; ++i) {
      Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
      if (fluid.active[i]) {
        const int64_t row_begin = fluid.pair_offsets[i];
        const int64_t row_count = fluid.pair_offsets[i + 1] - row_begin;
        const unsigned int* ids = fluid.neighbor_ids + row_begin;
        const Real* vg_row = fluid.v_gradW + 3 * row_begin;
        // No validity guard: the density pass zeroed vg for any pair whose
        // neighbor is outside the active range, so those contributions are
        // exactly zero; skipping the per-neighbor active[] load saves a random
        // byte read in every solver sweep.
        for (int64_t k = 0; k < row_count; ++k) {
          const int64_t j = static_cast<int64_t>(ids[k]);
          // coeff*grad == -(p_i+p_j) * (V_j*gradW) == -(p_i+p_j) * vg.
          const Real coeff = -(pressure[i] + pressure[j]);
          const Real* vg = vg_row + 3 * k;
          ax += coeff * vg[0];
          ay += coeff * vg[1];
          az += coeff * vg[2];
        }
        const Real mi = fluid.density0 * fluid.volumes[i];
        ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t slot, int64_t body) {
            Real dx[3], grad[3];
            BoundaryDisplacement(fluid, i, slot, dx);
            CubicKernelGrad(dx, fluid.support_radius, grad);
            const Real coeff = -pressure[i] * fluid.boundary_volumes[slot];
            const Real abx = coeff * grad[0];
            const Real aby = coeff * grad[1];
            const Real abz = coeff * grad[2];
            ax += abx;
            ay += aby;
            az += abz;
            if (accumulate_forces) {
              // Reaction force on the rigid body: f = -m_i * a_boundary.
              const Real fx = -mi * abx;
              const Real fy = -mi * aby;
              const Real fz = -mi * abz;
              const Real* xj = fluid.boundary_positions + 3 * slot;
              const Real* c = fluid.body_position + 3 * body;
              const Real rx = xj[0] - c[0];
              const Real ry = xj[1] - c[1];
              const Real rz = xj[2] - c[2];
              const int64_t fbase = 3 * (body * fluid.force_thread_stride + tid);
              fluid.body_force[fbase + 0] += fx;
              fluid.body_force[fbase + 1] += fy;
              fluid.body_force[fbase + 2] += fz;
              fluid.body_torque[fbase + 0] += ry * fz - rz * fy;
              fluid.body_torque[fbase + 1] += rz * fx - rx * fz;
              fluid.body_torque[fbase + 2] += rx * fy - ry * fx;
            }
        });
      }
      accel[3 * i + 0] = ax;
      accel[3 * i + 1] = ay;
      accel[3 * i + 2] = az;
    }
  }
}

void ComputeDensityChange(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    const Real* velocities,
    Real* out) {
  const int64_t n = fluid.active_count;
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real change = Real{0.0};
    if (fluid.active[i]) {
      const int64_t row_begin = fluid.pair_offsets[i];
      const int64_t row_count = fluid.pair_offsets[i + 1] - row_begin;
      const unsigned int* ids = fluid.neighbor_ids + row_begin;
      const Real* vg_row = fluid.v_gradW + 3 * row_begin;
      // No validity guard: vg is zero for pairs the old guard skipped (see
      // ComputePressureAccel).
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real* vg = vg_row + 3 * k;
        change += ((velocities[3 * i + 0] - velocities[3 * j + 0]) * vg[0] +
                   (velocities[3 * i + 1] - velocities[3 * j + 1]) * vg[1] +
                   (velocities[3 * i + 2] - velocities[3 * j + 2]) * vg[2]);
      }
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t /*body*/) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          CubicKernelGrad(dx, fluid.support_radius, grad);
          const Real vg[3] = {
              fluid.boundary_volumes[j] * grad[0],
              fluid.boundary_volumes[j] * grad[1],
              fluid.boundary_volumes[j] * grad[2],
          };
          const Real bv[3] = {
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 0] : Real{0},
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 1] : Real{0},
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 2] : Real{0},
          };
          change += (velocities[3 * i + 0] - bv[0]) * vg[0] +
                    (velocities[3 * i + 1] - bv[1]) * vg[1] +
                    (velocities[3 * i + 2] - bv[2]) * vg[2];
      });
    }
    out[i] = change;
  }
}

void ComputeAijPj(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    const Real* accel,
    const Real* body_linear_accel,
    const Real* body_angular_accel,
    Real* out) {
  const int64_t n = fluid.active_count;
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real value = Real{0.0};
    if (fluid.active[i]) {
      const int64_t row_begin = fluid.pair_offsets[i];
      const int64_t row_count = fluid.pair_offsets[i + 1] - row_begin;
      const unsigned int* ids = fluid.neighbor_ids + row_begin;
      const Real* vg_row = fluid.v_gradW + 3 * row_begin;
      // No validity guard: vg is zero for pairs the old guard skipped (see
      // ComputePressureAccel).
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real* vg = vg_row + 3 * k;
        value += ((accel[3 * i + 0] - accel[3 * j + 0]) * vg[0] +
                  (accel[3 * i + 1] - accel[3 * j + 1]) * vg[1] +
                  (accel[3 * i + 2] - accel[3 * j + 2]) * vg[2]);
      }
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t body) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          CubicKernelGrad(dx, fluid.support_radius, grad);
          const Real vg[3] = {
              fluid.boundary_volumes[j] * grad[0],
              fluid.boundary_volumes[j] * grad[1],
              fluid.boundary_volumes[j] * grad[2],
          };
          Real boundary_accel[3] = {0, 0, 0};
          if (body_linear_accel != nullptr && body_angular_accel != nullptr) {
            const Real* xj = fluid.boundary_positions + 3 * j;
            const Real* center = fluid.body_position + 3 * body;
            const Real r[3] = {xj[0] - center[0], xj[1] - center[1], xj[2] - center[2]};
            Real angular_point[3];
            Cross3(body_angular_accel + 3 * body, r, angular_point);
            for (int c = 0; c < 3; ++c) {
              boundary_accel[c] = body_linear_accel[3 * body + c] + angular_point[c];
            }
          }
          value += (accel[3 * i + 0] - boundary_accel[0]) * vg[0]
              + (accel[3 * i + 1] - boundary_accel[1]) * vg[1]
              + (accel[3 * i + 2] - boundary_accel[2]) * vg[2];
      });
    }
    out[i] = value;
  }
}

}  // namespace

void ComputeDensitiesAndFactors(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    Real* densities,
    Real* factors,
    Real* neighbor_counts,
    Real* boundary_kernel_sums,
    Real* v_gradW,
    int64_t* pair_offsets,
    unsigned int* neighbor_ids) {
  const int64_t n = fluid.active_count;
  const Real w0 = CubicKernel(Real{0.0}, fluid.support_radius);
  // Parallel blocked prefix sum for the CSR row offsets of precomputed
  // V_j*gradW. Every size-dependent phase is distributed across the OpenMP
  // team; only the prefix over the team-sized block totals is scalar.
  const int thread_count = std::max(1, omp_get_max_threads());
  std::vector<int64_t> block_sums(static_cast<size_t>(thread_count), 0);
  std::vector<int64_t> block_offsets(static_cast<size_t>(thread_count), 0);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    pair_offsets[i + 1] = static_cast<int64_t>(ps.neighbor_list(0, static_cast<unsigned int>(i)).size());
  }
  #pragma omp parallel for schedule(static)
  for (int t = 0; t < thread_count; ++t) {
    const int64_t begin = n * t / thread_count;
    const int64_t end = n * (t + 1) / thread_count;
    int64_t sum = 0;
    for (int64_t i = begin; i < end; ++i) sum += pair_offsets[i + 1];
    block_sums[static_cast<size_t>(t)] = sum;
  }
  for (int t = 1; t < thread_count; ++t) {
    block_offsets[static_cast<size_t>(t)] =
        block_offsets[static_cast<size_t>(t - 1)] + block_sums[static_cast<size_t>(t - 1)];
  }
  #pragma omp parallel for schedule(static)
  for (int t = 0; t < thread_count; ++t) {
    const int64_t begin = n * t / thread_count;
    const int64_t end = n * (t + 1) / thread_count;
    int64_t offset = block_offsets[static_cast<size_t>(t)];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t count = pair_offsets[i + 1];
      pair_offsets[i] = offset;
      offset += count;
    }
    if (t == thread_count - 1) pair_offsets[n] = offset;
  }
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real rho_sum = fluid.active[i] ? fluid.volumes[i] * w0 : Real{0.0};
    Real grad_i[3] = {Real{0.0}, Real{0.0}, Real{0.0}};
    Real sum_grad_sq = Real{0.0};
    Real boundary_kernel_sum = Real{0.0};
    Real count = Real{0.0};
    Real* vg_row = v_gradW + 3 * pair_offsets[i];
    unsigned int* ids_row = neighbor_ids + pair_offsets[i];
    {
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      const bool active_i = fluid.active[i];
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const int64_t j = static_cast<int64_t>(neighbors[k]);
        ids_row[k] = neighbors[k];
        Real* vg = vg_row + 3 * k;
        if (!active_i || j < 0 || j >= n || !fluid.active[j]) {
          vg[0] = Real{0}; vg[1] = Real{0}; vg[2] = Real{0};
          continue;
        }
        Real dx[3], grad[3];
        Displacement(fluid.positions, i, j, dx);
        rho_sum += fluid.volumes[j] * CubicKernelAndGrad(dx, fluid.support_radius, grad);
        // V_j*gradW: used here for the factor AND stored for the solves.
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
              fluid.boundary_volumes[j] * CubicKernelAndGrad(dx, fluid.support_radius, grad);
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
    factors[i] = (sum_grad_sq > Real{1.0e-5}) ? Real{1.0} / sum_grad_sq : Real{0.0};
    neighbor_counts[i] = count;
    boundary_kernel_sums[i] = boundary_kernel_sum;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) {
    densities[i] = fluid.density0;
    factors[i] = Real{0.0};
    neighbor_counts[i] = Real{0.0};
    boundary_kernel_sums[i] = Real{0.0};
  }
}

void SolveDivergence(
    const FluidModelView& fluid,
    const SimulationDataDFSPHView& data,
    CompactNSearch::PointSet const& ps,
    Real dt,
    const SolverConfig& config,
    const Real* neighbor_counts,
    Real* velocities_out,
    Real* pressure_out,
    Real* diagnostics) {
  const int64_t n = fluid.active_count;
  Copy3(fluid.velocities, velocities_out, fluid.capacity);
  DfsphScratch& scratch = Scratch(n);
  Real* density_change = scratch.density_change.data();
  Real* pressure = scratch.pressure.data();
  Real* accel = scratch.accel.data();
  Real* aij = scratch.aij.data();
  ComputeDensityChange(ps, fluid, fluid.velocities, density_change);
  const Real eta = (config.max_error_percent * Real{0.01} * fluid.density0) / dt;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const bool valid = fluid.active[i] && neighbor_counts[i] >= Real{20.0};
    const Real dc = valid ? std::max(density_change[i], Real{0.0}) : Real{0.0};
    density_change[i] = dc;
    pressure[i] = (config.warmstart && dc > Real{0.0})
        ? Real{0.5} * std::min(data.pressure_rho2_v[i], Real{0.5}) / dt
        : dc * data.factors[i] / dt;
  }
  int iterations = 0;
  Real avg_error = std::numeric_limits<Real>::infinity();
  while ((iterations < config.min_iterations || avg_error > eta) && iterations < config.max_iterations) {
    ClearBodyReaction(fluid);
    ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/true);
    ComputeTrialBodyAcceleration(fluid, scratch);
    ComputeAijPj(ps, fluid, accel, scratch.body_linear_accel.data(),
                 scratch.body_angular_accel.data(), aij);
    // Fused pressure update + mean-error reduction: one sweep instead of an
    // update pass followed by a separate residual-array reduction.
    double err_sum = 0.0;
    int64_t err_count = 0;
    #pragma omp parallel for schedule(static) reduction(+:err_sum,err_count)
    for (int64_t i = 0; i < n; ++i) {
      const Real diff = -density_change[i] - dt * aij[i];
      if (fluid.active[i]) {
        Real value = std::min(diff, Real{0.0});
        if (neighbor_counts[i] < Real{20.0}) value = Real{0.0};
        err_sum += static_cast<double>(-fluid.density0 * value);
        err_count += 1;
      }
      pressure[i] = std::max(
          pressure[i] - config.jacobi_omega * diff * data.factors[i] / dt,
          Real{0.0});
    }
    avg_error = static_cast<Real>(err_sum / std::max<int64_t>(err_count, 1));
    ++iterations;
  }
  // Final acceleration pass applies the fluid->rigid reaction forces.
  ClearBodyReaction(fluid);
  ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/true);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    if (fluid.active[i]) {
      velocities_out[3 * i + 0] = fluid.velocities[3 * i + 0] + dt * accel[3 * i + 0];
      velocities_out[3 * i + 1] = fluid.velocities[3 * i + 1] + dt * accel[3 * i + 1];
      velocities_out[3 * i + 2] = fluid.velocities[3 * i + 2] + dt * accel[3 * i + 2];
      pressure_out[i] = pressure[i] * dt;
    } else {
      pressure_out[i] = Real{0.0};
    }
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) pressure_out[i] = Real{0.0};
  diagnostics[4] = static_cast<Real>(iterations);
  diagnostics[5] = avg_error;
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
    accelerations[3 * i + 2] = a ? config.gravity[2] : Real{0.0};
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) {
    accelerations[3 * i + 0] = Real{0.0};
    accelerations[3 * i + 1] = Real{0.0};
    accelerations[3 * i + 2] = Real{0.0};
  }
  ApplyViscosity(config.viscosity_method, fluid, ps, config, accelerations);
  diagnostics[6] = Real{1.0};
}

void UpdateTimeStepCFL(
    const Real* velocities,
    const Real* accelerations,
    const bool* active,
    int64_t active_count,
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
  Real next = config.cfl_factor * Real{0.4} * config.particle_diameter / std::sqrt(max_v2);
  next = std::min(config.dt_max, std::max(config.dt_min, next));
  dt_out[0] = next;
  diagnostics[7] = std::sqrt(max_v2);
}

void SolvePressure(
    const FluidModelView& fluid,
    const SimulationDataDFSPHView& data,
    CompactNSearch::PointSet const& ps,
    Real dt,
    const SolverConfig& config,
    Real* velocities_out,
    Real* pressure_out,
    Real* diagnostics) {
  const int64_t n = fluid.active_count;
  Copy3(fluid.velocities, velocities_out, fluid.capacity);
  DfsphScratch& scratch = Scratch(n);
  Real* density_change = scratch.density_change.data();
  Real* density_adv = scratch.density_adv.data();
  Real* pressure = scratch.pressure.data();
  Real* accel = scratch.accel.data();
  Real* aij = scratch.aij.data();
  ComputeDensityChange(ps, fluid, fluid.velocities, density_change);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    density_adv[i] = fluid.densities[i] / fluid.density0 + dt * density_change[i];
    pressure[i] = (config.warmstart && density_adv[i] > Real{1.0})
        ? Real{0.5} * std::min(data.pressure_rho2[i], Real{0.00025}) / (dt * dt)
        : std::max(density_adv[i] - Real{1.0}, Real{0.0}) * data.factors[i] / (dt * dt);
  }
  const Real eta = config.max_error_percent * Real{0.01} * fluid.density0;
  int iterations = 0;
  Real avg_error = std::numeric_limits<Real>::infinity();
  while ((iterations < config.min_iterations || avg_error > eta) && iterations < config.max_iterations) {
    ClearBodyReaction(fluid);
    ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/true);
    ComputeTrialBodyAcceleration(fluid, scratch);
    ComputeAijPj(ps, fluid, accel, scratch.body_linear_accel.data(),
                 scratch.body_angular_accel.data(), aij);
    // Fused pressure update + mean-error reduction: one sweep instead of an
    // update pass followed by a separate residual-array reduction.
    double err_sum = 0.0;
    int64_t err_count = 0;
    #pragma omp parallel for schedule(static) reduction(+:err_sum,err_count)
    for (int64_t i = 0; i < n; ++i) {
      const Real diff = Real{1.0} - density_adv[i] - dt * dt * aij[i];
      if (fluid.active[i]) {
        err_sum += static_cast<double>(-fluid.density0 * std::min(diff, Real{0.0}));
        err_count += 1;
      }
      pressure[i] = std::max(
          pressure[i] - config.jacobi_omega * diff * data.factors[i] / (dt * dt),
          Real{0.0});
    }
    avg_error = static_cast<Real>(err_sum / std::max<int64_t>(err_count, 1));
    ++iterations;
  }
  // Final acceleration pass applies the fluid->rigid reaction forces.
  ClearBodyReaction(fluid);
  ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/true);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    if (fluid.active[i]) {
      velocities_out[3 * i + 0] = fluid.velocities[3 * i + 0] + dt * accel[3 * i + 0];
      velocities_out[3 * i + 1] = fluid.velocities[3 * i + 1] + dt * accel[3 * i + 1];
      velocities_out[3 * i + 2] = fluid.velocities[3 * i + 2] + dt * accel[3 * i + 2];
      pressure_out[i] = pressure[i] * dt * dt;
    } else {
      pressure_out[i] = Real{0.0};
    }
  }
  #pragma omp parallel for schedule(static)
  for (int64_t i = n; i < fluid.capacity; ++i) pressure_out[i] = Real{0.0};
  diagnostics[8] = static_cast<Real>(iterations);
  diagnostics[9] = avg_error;
}

void Integrate(
    const Real* positions,
    const Real* velocities,
    const Real* densities,
    const Real* masses,
    const Real* volumes,
    const Real* factors,
    const Real* pressure_rho2,
    const Real* pressure_rho2_v,
    const bool* active,
    int64_t capacity,
    int64_t active_count,
    Real dt,
    Real* positions_out,
    Real* velocities_out,
    Real* densities_out,
    Real* masses_out,
    Real* volumes_out,
    Real* factors_out,
    Real* pressure_out,
    Real* pressure_v_out,
    bool* active_out,
    Real* diagnostics) {
  Copy3(positions, positions_out, capacity);
  Copy3(velocities, velocities_out, capacity);
  Copy1(densities, densities_out, capacity);
  Copy1(masses, masses_out, capacity);
  Copy1(volumes, volumes_out, capacity);
  Copy1(factors, factors_out, capacity);
  Copy1(pressure_rho2, pressure_out, capacity);
  Copy1(pressure_rho2_v, pressure_v_out, capacity);
  Copy1(active, active_out, capacity);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < active_count; ++i) {
    if (!active[i]) continue;
    positions_out[3 * i + 0] = positions[3 * i + 0] + dt * velocities[3 * i + 0];
    positions_out[3 * i + 1] = positions[3 * i + 1] + dt * velocities[3 * i + 1];
    positions_out[3 * i + 2] = positions[3 * i + 2] + dt * velocities[3 * i + 2];
  }
  diagnostics[10] = static_cast<Real>(active_count);
}

}  // namespace hagelslag
