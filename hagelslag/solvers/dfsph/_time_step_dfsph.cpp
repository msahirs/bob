#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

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

struct DFSPHWorkspace {
  std::vector<Real> source;
  std::vector<Real> accel;
  std::vector<Real> body_linear_accel;
  std::vector<Real> body_angular_accel;
};

// An FFI invocation can overlap an invocation from another DFSPH instance.
// Keep workspace ownership per caller thread: a process-global mutable scratch
// races in that situation and can invalidate raw pointers used by the OpenMP
// kernels below.  The outer call is serial with respect to its own OpenMP
// regions, so the workspace is still reused between divergence and pressure
// solves on one simulation thread.
inline DFSPHWorkspace& GetDFSPHWorkspace(int64_t particle_count) {
  thread_local DFSPHWorkspace workspace;
  workspace.source.resize(particle_count);
  workspace.accel.resize(3 * particle_count);
  return workspace;
}

void ClearBodyReaction(const FluidModelView& fluid) {
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr) return;
  const int64_t count =
      fluid.boundary_body_count * fluid.force_thread_stride * fluid.force_slot_reals;
  std::fill(fluid.body_force, fluid.body_force + count, Real{0});
  std::fill(fluid.body_torque, fluid.body_torque + count, Real{0});
}

bool AnyDynamicBody(const FluidModelView& fluid) {
  if (fluid.body_dynamic == nullptr) return false;
  for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
    if (fluid.body_dynamic[b]) return true;
  }
  return false;
}

void ComputeTrialBodyAcceleration(
    const FluidModelView& fluid, DFSPHWorkspace& scratch, bool any_dynamic) {
  const int64_t body_count = fluid.boundary_body_count;
  if (!any_dynamic || fluid.body_force == nullptr || fluid.body_inv_mass == nullptr ||
      fluid.body_world_inertia_inverse == nullptr) return;
  scratch.body_linear_accel.resize(static_cast<size_t>(body_count) * 3);
  scratch.body_angular_accel.resize(static_cast<size_t>(body_count) * 3);
  std::fill(scratch.body_linear_accel.begin(), scratch.body_linear_accel.end(), Real{0});
  std::fill(scratch.body_angular_accel.begin(), scratch.body_angular_accel.end(), Real{0});
  #pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < body_count; ++b) {
    if (!fluid.body_dynamic[b]) continue;
    Real force[3] = {0, 0, 0};
    Real torque[3] = {0, 0, 0};
    for (int64_t t = 0; t < fluid.force_thread_stride; ++t) {
      const int64_t base = fluid.BodyForceBase(b, t);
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
inline void ComputePressureAccelForParticle(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    Real* pressure,
    Real* accel,
    bool accumulate_forces,
    int tid,
    int64_t i,
    Real* velocities_out,
    Real velocity_step) {
      Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
      if (fluid.active[i]) {
        const int64_t row_begin = fluid.v_gradW_offsets[i];
        const int64_t row_count = fluid.v_gradW_offsets[i + 1] - row_begin;
        const Real* vg_row = fluid.v_gradW + 3 * row_begin;
        const unsigned int* ids = fluid.neighbor_ids + row_begin;
        for (int64_t k = 0; k < row_count; ++k) {
          const int64_t j = static_cast<int64_t>(ids[k]);
          const Real* vg = vg_row + 3 * k;
          const Real coeff = -(pressure[i] + pressure[j]);
          ax += coeff * vg[0];
          ay += coeff * vg[1];
          az += coeff * vg[2];
        }
        const Real mi = fluid.density0 * fluid.volumes[i];
        ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t slot, int64_t body) {
            Real dx[3], grad[3];
            BoundaryDisplacement(fluid, i, slot, dx);
            CubicKernelGrad(dx, fluid.support_radius, grad, fluid.sim2d);
            const Real coeff = -pressure[i] * fluid.boundary_volumes[slot];
            const Real abx = coeff * grad[0];
            const Real aby = coeff * grad[1];
            const Real abz = coeff * grad[2];
            ax += abx;
            ay += aby;
            az += abz;
            if (accumulate_forces && fluid.body_dynamic[body]) {
              // Reaction force on the rigid body: f = -m_i * a_boundary.
              const Real fx = -mi * abx;
              const Real fy = -mi * aby;
              const Real fz = -mi * abz;
              const Real* xj = fluid.boundary_positions + 3 * slot;
              const Real* c = fluid.body_position + 3 * body;
              const Real rx = xj[0] - c[0];
              const Real ry = xj[1] - c[1];
              const Real rz = xj[2] - c[2];
              const int64_t fbase = fluid.BodyForceBase(body, tid);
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
      if (velocities_out != nullptr) {
        if (fluid.active[i]) {
          velocities_out[3 * i + 0] = fluid.velocities[3 * i + 0] + velocity_step * ax;
          velocities_out[3 * i + 1] = fluid.velocities[3 * i + 1] + velocity_step * ay;
          velocities_out[3 * i + 2] = fluid.sim2d
              ? Real{0} : fluid.velocities[3 * i + 2] + velocity_step * az;
        }
      }
}

void ComputePressureAccel(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    Real* pressure,
    Real* accel,
    bool apply_boundary_forces = false,
    Real* velocities_out = nullptr,
    Real velocity_step = Real{0}) {
  const int64_t n = fluid.active_count;
  const bool accumulate_forces =
      apply_boundary_forces && fluid.body_force != nullptr && fluid.body_torque != nullptr;
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    HAGELSLAG_GATHER_FOR
    for (int64_t i = 0; i < n; ++i) {
      ComputePressureAccelForParticle(
          ps, fluid, pressure, accel, accumulate_forces, tid, i,
          velocities_out, velocity_step);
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
      const int64_t row_begin = fluid.v_gradW_offsets[i];
      const int64_t row_count = fluid.v_gradW_offsets[i + 1] - row_begin;
      const Real* vg_row = fluid.v_gradW + 3 * row_begin;
      const unsigned int* ids = fluid.neighbor_ids + row_begin;
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real* vg = vg_row + 3 * k;
        change +=
            (velocities[3 * i + 0] - velocities[3 * j + 0]) * vg[0] +
            (velocities[3 * i + 1] - velocities[3 * j + 1]) * vg[1] +
            (velocities[3 * i + 2] - velocities[3 * j + 2]) * vg[2];
      }
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t /*body*/) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          CubicKernelGrad(dx, fluid.support_radius, grad, fluid.sim2d);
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

Real ComputeAijPj(
    CompactNSearch::PointSet const& ps,
    const FluidModelView& fluid,
    const Real* accel,
    const Real* body_linear_accel,
    const Real* body_angular_accel,
    int64_t i) {
  const int64_t n = fluid.active_count;
  Real value = Real{0};
  if (fluid.active[i]) {
      const int64_t row_begin = fluid.v_gradW_offsets[i];
      const int64_t row_count = fluid.v_gradW_offsets[i + 1] - row_begin;
      const Real* vg_row = fluid.v_gradW + 3 * row_begin;
      const unsigned int* ids = fluid.neighbor_ids + row_begin;
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real* vg = vg_row + 3 * k;
        value +=
            (accel[3 * i + 0] - accel[3 * j + 0]) * vg[0] +
            (accel[3 * i + 1] - accel[3 * j + 1]) * vg[1] +
            (accel[3 * i + 2] - accel[3 * j + 2]) * vg[2];
      }
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t body) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          CubicKernelGrad(dx, fluid.support_radius, grad, fluid.sim2d);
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
  return value;
}

}  // namespace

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
  DFSPHWorkspace& scratch = GetDFSPHWorkspace(n);
  Real* density_change = scratch.source.data();
  Real* pressure = pressure_out;
  Real* accel = scratch.accel.data();
  ComputeDensityChange(ps, fluid, fluid.velocities, density_change);
  const Real eta = (config.max_error_percent * Real{0.01} * fluid.density0) / dt;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const Real min_neighbors = fluid.sim2d ? Real{7.0} : Real{20.0};
    const bool valid = fluid.active[i] && neighbor_counts[i] >= min_neighbors;
    const Real dc = valid ? std::max(density_change[i], Real{0.0}) : Real{0.0};
    density_change[i] = dc;
    // DFSPH warm start, mirroring SPlisHSPlasH warmstartDivergenceSolve:
    // 0.5 * min(pv_rho2, 0.5) * invH.  The 0.5 relaxation is not IISPH-specific
    // -- TimeStepDFSPH::divergenceSolve applies it verbatim.  Reusing the full
    // previous stiffness overshoots on the first iteration.
    pressure[i] = (config.warmstart && dc > Real{0.0})
        ? Real{0.5} * std::min(data.pressure_rho2_v[i], Real{0.5}) / dt
        : dc * data.factors[i] / dt;
  }
  // Fluid->rigid reaction forces are only needed inside the Jacobi loop when a
  // dynamic body is present (they feed back into ComputeAijPj via
  // ComputeTrialBodyAcceleration). SPlisHSPlasH's own computePressureAccel
  // defaults applyBoundaryForces to false for exactly this reason: the
  // per-contact force/torque accumulation is otherwise pure waste, discarded
  // by ClearBodyReaction on the next iteration. The final pass below always
  // recomputes it regardless, since that result is the one actually used.
  const bool any_dynamic = AnyDynamicBody(fluid);
  int iterations = 0;
  Real avg_error = std::numeric_limits<Real>::infinity();
  while ((iterations < config.min_iterations || avg_error > eta) && iterations < config.max_iterations) {
    if (any_dynamic) ClearBodyReaction(fluid);
    ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/any_dynamic);
    ComputeTrialBodyAcceleration(fluid, scratch, any_dynamic);
    // Compute A*p directly in the pressure update. It is consumed once, so a
    // per-particle intermediate array only adds memory traffic and storage.
    double err_sum = 0.0;
    int64_t err_count = 0;
    #pragma omp parallel for schedule(static) reduction(+:err_sum,err_count)
    for (int64_t i = 0; i < n; ++i) {
      const Real aij = ComputeAijPj(
          ps, fluid, accel,
          any_dynamic ? scratch.body_linear_accel.data() : nullptr,
          any_dynamic ? scratch.body_angular_accel.data() : nullptr, i);
      const Real diff = -density_change[i] - dt * aij;
      if (fluid.active[i]) {
        Real value = std::min(diff, Real{0.0});
        if (neighbor_counts[i] < (fluid.sim2d ? Real{7.0} : Real{20.0})) value = Real{0.0};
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
  if (any_dynamic) ClearBodyReaction(fluid);
  ComputePressureAccel(
      ps, fluid, pressure, accel, /*apply_boundary_forces=*/any_dynamic,
      velocities_out, dt);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < fluid.capacity; ++i) {
    pressure_out[i] = i < n && fluid.active[i] ? pressure_out[i] * dt : Real{0};
  }
  diagnostics[4] = static_cast<Real>(iterations);
  diagnostics[5] = avg_error;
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
  DFSPHWorkspace& scratch = GetDFSPHWorkspace(n);
  Real* density_adv = scratch.source.data();
  Real* pressure = pressure_out;
  Real* accel = scratch.accel.data();
  ComputeDensityChange(ps, fluid, fluid.velocities, density_adv);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    density_adv[i] = fluid.densities[i] / fluid.density0 + dt * density_adv[i];
    // DFSPH warm start, mirroring SPlisHSPlasH pressureSolve:
    // 0.5 * min(p_rho2, 0.00025) * invH2.
    pressure[i] = (config.warmstart && density_adv[i] > Real{1.0})
        ? Real{0.5} * std::min(data.pressure_rho2[i], Real{0.00025}) / (dt * dt)
        : std::max(density_adv[i] - Real{1.0}, Real{0.0}) * data.factors[i] / (dt * dt);
  }
  const Real eta = config.max_error_percent * Real{0.01} * fluid.density0;
  // See SolveDivergence: fluid->rigid reaction forces only matter inside the
  // loop when a dynamic body is present.
  const bool any_dynamic = AnyDynamicBody(fluid);
  int iterations = 0;
  Real avg_error = std::numeric_limits<Real>::infinity();
  while ((iterations < config.min_iterations || avg_error > eta) && iterations < config.max_iterations) {
    if (any_dynamic) ClearBodyReaction(fluid);
    ComputePressureAccel(ps, fluid, pressure, accel, /*apply_boundary_forces=*/any_dynamic);
    ComputeTrialBodyAcceleration(fluid, scratch, any_dynamic);
    // As in the divergence solve, consume A*p immediately and avoid an aij[]
    // intermediate that has no reuse.
    double err_sum = 0.0;
    int64_t err_count = 0;
    #pragma omp parallel for schedule(static) reduction(+:err_sum,err_count)
    for (int64_t i = 0; i < n; ++i) {
      const Real aij = ComputeAijPj(
          ps, fluid, accel,
          any_dynamic ? scratch.body_linear_accel.data() : nullptr,
          any_dynamic ? scratch.body_angular_accel.data() : nullptr, i);
      const Real diff = Real{1.0} - density_adv[i] - dt * dt * aij;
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
  if (any_dynamic) ClearBodyReaction(fluid);
  ComputePressureAccel(
      ps, fluid, pressure, accel, /*apply_boundary_forces=*/any_dynamic,
      velocities_out, dt);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < fluid.capacity; ++i) {
    pressure_out[i] = i < n && fluid.active[i] ? pressure_out[i] * dt * dt : Real{0};
  }
  diagnostics[8] = static_cast<Real>(iterations);
  diagnostics[9] = avg_error;
}

}  // namespace hagelslag
