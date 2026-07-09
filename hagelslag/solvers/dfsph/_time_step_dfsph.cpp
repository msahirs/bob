#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_kernels.h"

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

struct DfsphScratch {
  std::vector<Real> density_change;
  std::vector<Real> density_adv;
  std::vector<Real> pressure;
  std::vector<Real> accel;
  std::vector<Real> aij;
  std::vector<Real> residual;
};

thread_local DfsphScratch g_scratch;

inline DfsphScratch& Scratch(int64_t n) {
  DfsphScratch& scratch = g_scratch;
  scratch.density_change.resize(n);
  scratch.density_adv.resize(n);
  scratch.pressure.resize(n);
  scratch.accel.resize(3 * n);
  scratch.aij.resize(n);
  scratch.residual.resize(n);
  return scratch;
}

inline bool HasBoundaryData(const FluidModelView& fluid) {
  return fluid.boundary_count > 0 && fluid.boundary_positions != nullptr && fluid.boundary_volumes != nullptr;
}

inline bool HasStaticBoundary(const FluidModelView& fluid) {
  return HasBoundaryData(fluid) && fluid.boundary_mode == 0;
}

inline bool HasAlignedBoundary(const FluidModelView& fluid) {
  return HasBoundaryData(fluid) && fluid.boundary_mode == 1;
}

// slot indexes the flattened per-body boundary buffers: for the aligned
// (Bender) path slot = body * boundary_count + i; for the static (Akinci) path
// there is a single body so slot is just the boundary particle index j.
inline bool ValidBoundaryVolume(const FluidModelView& fluid, int64_t slot) {
  return slot >= 0 && slot < fluid.boundary_body_count * fluid.boundary_count &&
         fluid.boundary_volumes[slot] > Real{0.0};
}

inline void BoundaryDisplacement(const FluidModelView& fluid, int64_t i, int64_t slot, Real* dx) {
  dx[0] = fluid.positions[3 * i + 0] - fluid.boundary_positions[3 * slot + 0];
  dx[1] = fluid.positions[3 * i + 1] - fluid.boundary_positions[3 * slot + 1];
  dx[2] = fluid.positions[3 * i + 2] - fluid.boundary_positions[3 * slot + 2];
}

// Invokes fn(slot, body) for every active boundary contact of fluid particle i.
// Aligned boundaries store one contact per (body, particle); iterate all bodies.
// Static boundaries use the neighbor search over boundary particles (body 0).
template <typename Fn>
inline void ForEachBoundaryNeighbor(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    int64_t i,
    Fn&& fn) {
  if (HasAlignedBoundary(fluid)) {
    for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
      const int64_t slot = b * fluid.boundary_count + i;
      if (ValidBoundaryVolume(fluid, slot)) fn(slot, b);
    }
    return;
  }
  if (!HasStaticBoundary(fluid)) return;
  auto const& boundary_neighbors = ps.neighbor_list(1, static_cast<unsigned int>(i));
  for (unsigned int j_u : boundary_neighbors) {
    const int64_t j = static_cast<int64_t>(j_u);
    if (ValidBoundaryVolume(fluid, j)) fn(j, int64_t{0});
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
        auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
        const Real* vg_row = fluid.v_gradW + 3 * fluid.pair_offsets[i];
        for (size_t k = 0; k < neighbors.size(); ++k) {
          const int64_t j = static_cast<int64_t>(neighbors[k]);
          if (j < 0 || j >= n || !fluid.active[j]) continue;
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
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      const Real* vg_row = fluid.v_gradW + 3 * fluid.pair_offsets[i];
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const int64_t j = static_cast<int64_t>(neighbors[k]);
        if (j < 0 || j >= n || !fluid.active[j]) continue;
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
    Real* out) {
  const int64_t n = fluid.active_count;
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real value = Real{0.0};
    if (fluid.active[i]) {
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      const Real* vg_row = fluid.v_gradW + 3 * fluid.pair_offsets[i];
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const int64_t j = static_cast<int64_t>(neighbors[k]);
        if (j < 0 || j >= n || !fluid.active[j]) continue;
        const Real* vg = vg_row + 3 * k;
        value += ((accel[3 * i + 0] - accel[3 * j + 0]) * vg[0] +
                  (accel[3 * i + 1] - accel[3 * j + 1]) * vg[1] +
                  (accel[3 * i + 2] - accel[3 * j + 2]) * vg[2]);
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
          value += accel[3 * i + 0] * vg[0] + accel[3 * i + 1] * vg[1] + accel[3 * i + 2] * vg[2];
      });
    }
    out[i] = value;
  }
}

Real ActiveMeanError(const bool* active, int64_t n, const std::vector<Real>& residual, Real density0) {
  double sum = 0.0;
  int64_t count = 0;
  #pragma omp parallel for reduction(+:sum,count) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    if (active[i]) {
      sum += -density0 * residual[i];
      count += 1;
    }
  }
  return static_cast<Real>(sum / std::max<int64_t>(count, 1));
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
    int64_t* pair_offsets) {
  const int64_t n = fluid.active_count;
  const Real w0 = CubicKernel(Real{0.0}, fluid.support_radius);
  // CSR row offsets for the precomputed V_j*gradW written in this same pass.
  pair_offsets[0] = 0;
  for (int64_t i = 0; i < n; ++i) {
    pair_offsets[i + 1] = pair_offsets[i] + static_cast<int64_t>(ps.neighbor_list(0, static_cast<unsigned int>(i)).size());
  }
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real rho_sum = fluid.active[i] ? fluid.volumes[i] * w0 : Real{0.0};
    Real grad_i[3] = {Real{0.0}, Real{0.0}, Real{0.0}};
    Real sum_grad_sq = Real{0.0};
    Real boundary_kernel_sum = Real{0.0};
    Real count = Real{0.0};
    Real* vg_row = v_gradW + 3 * pair_offsets[i];
    {
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      const bool active_i = fluid.active[i];
      for (size_t k = 0; k < neighbors.size(); ++k) {
        const int64_t j = static_cast<int64_t>(neighbors[k]);
        Real* vg = vg_row + 3 * k;
        if (!active_i || j < 0 || j >= n || !fluid.active[j]) {
          vg[0] = Real{0}; vg[1] = Real{0}; vg[2] = Real{0};
          continue;
        }
        Real dx[3], grad[3];
        Displacement(fluid.positions, i, j, dx);
        const Real r = std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
        rho_sum += fluid.volumes[j] * CubicKernel(r, fluid.support_radius);
        CubicKernelGrad(dx, fluid.support_radius, grad);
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
          const Real r = std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
          const Real weighted_kernel = fluid.boundary_volumes[j] * CubicKernel(r, fluid.support_radius);
          rho_sum += weighted_kernel;
          boundary_kernel_sum += weighted_kernel;
          CubicKernelGrad(dx, fluid.support_radius, grad);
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
  Real* residual = scratch.residual.data();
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
    ComputePressureAccel(ps, fluid, pressure, accel);
    ComputeAijPj(ps, fluid, accel, aij);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      Real value = std::min(-density_change[i] - dt * aij[i], Real{0.0});
      if (!fluid.active[i] || neighbor_counts[i] < Real{20.0}) value = Real{0.0};
      residual[i] = value;
      pressure[i] = std::max(
          pressure[i] - config.jacobi_omega * (-density_change[i] - dt * aij[i]) * data.factors[i] / dt,
          Real{0.0});
    }
    avg_error = ActiveMeanError(fluid.active, n, scratch.residual, fluid.density0);
    ++iterations;
  }
  // Final acceleration pass applies the fluid->rigid reaction forces.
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
  const Real h2 = fluid.support_radius * fluid.support_radius;
  HAGELSLAG_GATHER_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    Real ax = config.gravity[0], ay = config.gravity[1], az = config.gravity[2];
    if (fluid.active[i]) {
      auto const& neighbors = ps.neighbor_list(0, static_cast<unsigned int>(i));
      for (unsigned int j_u : neighbors) {
        const int64_t j = static_cast<int64_t>(j_u);
        if (j < 0 || j >= n || !fluid.active[j]) continue;
        Real dx[3], grad[3];
        Displacement(fluid.positions, i, j, dx);
        CubicKernelGrad(dx, fluid.support_radius, grad);
        const Real dist2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        const Real vel_diff[3] = {
            fluid.velocities[3 * i + 0] - fluid.velocities[3 * j + 0],
            fluid.velocities[3 * i + 1] - fluid.velocities[3 * j + 1],
            fluid.velocities[3 * i + 2] - fluid.velocities[3 * j + 2],
        };
        const Real projected = vel_diff[0] * dx[0] + vel_diff[1] * dx[1] + vel_diff[2] * dx[2];
        const Real coeff = (Real{10.0} * config.viscosity * fluid.density0 * fluid.volumes[j] * projected) /
            ((fluid.densities[j] + Real{1.0e-9}) * (dist2 + Real{0.01} * h2));
        ax += coeff * grad[0];
        ay += coeff * grad[1];
        az += coeff * grad[2];
      }
      ForEachBoundaryNeighbor(fluid, ps, i, [&](int64_t j, int64_t /*body*/) {
          Real dx[3], grad[3];
          BoundaryDisplacement(fluid, i, j, dx);
          CubicKernelGrad(dx, fluid.support_radius, grad);
          const Real dist2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
          const Real bv[3] = {
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 0] : Real{0},
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 1] : Real{0},
              fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 2] : Real{0},
          };
          const Real projected =
              (fluid.velocities[3 * i + 0] - bv[0]) * dx[0] +
              (fluid.velocities[3 * i + 1] - bv[1]) * dx[1] +
              (fluid.velocities[3 * i + 2] - bv[2]) * dx[2];
          const Real coeff = (Real{10.0} * config.boundary_viscosity * fluid.density0 * fluid.boundary_volumes[j] * projected) /
              ((fluid.densities[i] + Real{1.0e-9}) * (dist2 + Real{0.01} * h2));
          ax += coeff * grad[0];
          ay += coeff * grad[1];
          az += coeff * grad[2];
      });
    } else {
      ax = ay = az = Real{0.0};
    }
    accelerations[3 * i + 0] = ax;
    accelerations[3 * i + 1] = ay;
    accelerations[3 * i + 2] = az;
  }
  for (int64_t i = n; i < fluid.capacity; ++i) {
    accelerations[3 * i + 0] = Real{0.0};
    accelerations[3 * i + 1] = Real{0.0};
    accelerations[3 * i + 2] = Real{0.0};
  }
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
  Real* residual = scratch.residual.data();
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
    ComputePressureAccel(ps, fluid, pressure, accel);
    ComputeAijPj(ps, fluid, accel, aij);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      const Real value = std::min(Real{1.0} - density_adv[i] - dt * dt * aij[i], Real{0.0});
      residual[i] = fluid.active[i] ? value : Real{0.0};
      pressure[i] = std::max(
          pressure[i] - config.jacobi_omega * (Real{1.0} - density_adv[i] - dt * dt * aij[i]) * data.factors[i] / (dt * dt),
          Real{0.0});
    }
    avg_error = ActiveMeanError(fluid.active, n, scratch.residual, fluid.density0);
    ++iterations;
  }
  // Final acceleration pass applies the fluid->rigid reaction forces.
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
