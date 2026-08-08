#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"
#include "hagelslag/solvers/dfsph/_projection_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

// OMP loop schedule for the per-particle neighbor-gather kernels. static wins
// on this workload: with Z-order-sorted particles the chunks are already
// balanced, and static keeps each thread on a contiguous particle range (better
// cache locality) with no per-chunk dispatch overhead. Benchmarked static >
// guided > dynamic at 1/2/4/8 threads on a 1M-particle case. Overridable at
// build time, e.g. -DHAGELSLAG_GATHER_SCHEDULE='guided'.
#ifndef HAGELSLAG_GATHER_SCHEDULE
#define HAGELSLAG_GATHER_SCHEDULE static
#endif
#define HAGELSLAG_STR2(x) #x
#define HAGELSLAG_STR(x) HAGELSLAG_STR2(x)
#define HAGELSLAG_GATHER_FOR _Pragma(HAGELSLAG_STR(omp for schedule(HAGELSLAG_GATHER_SCHEDULE)))
#define HAGELSLAG_GATHER_PARALLEL_FOR _Pragma(HAGELSLAG_STR(omp parallel for schedule(HAGELSLAG_GATHER_SCHEDULE)))

namespace hagelslag {
namespace dfsph_detail {

inline void crossProduct(const Real *a, const Real *b, Real *result) {
  result[0] = a[1] * b[2] - a[2] * b[1];
  result[1] = a[2] * b[0] - a[0] * b[2];
  result[2] = a[0] * b[1] - a[1] * b[0];
}

inline void multiplyMatrixVector(const Real *matrix, const Real *vector,
                                 Real *result) {
  result[0] =
      matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
  result[1] =
      matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
  result[2] =
      matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
}

void clearBoundaryForces(const FluidModelView &fluid) {
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr)
    return;
  const int64_t count = fluid.boundary_body_count * fluid.force_thread_stride *
                        fluid.force_slot_reals;
  std::fill(fluid.body_force, fluid.body_force + count, Real{0});
  std::fill(fluid.body_torque, fluid.body_torque + count, Real{0});
}

bool hasDynamicBoundary(const FluidModelView &fluid) {
  if (fluid.body_dynamic == nullptr)
    return false;
  for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
    if (fluid.body_dynamic[b])
      return true;
  }
  return false;
}

void computeTrialBoundaryAcceleration(const FluidModelView &fluid,
                                      const SimulationDataDFSPHView &data,
                                      bool has_dynamic_boundary) {
  const int64_t body_count = fluid.boundary_body_count;
  if (!has_dynamic_boundary || fluid.body_force == nullptr ||
      fluid.body_inv_mass == nullptr ||
      fluid.body_world_inertia_inverse == nullptr)
    return;
  std::fill(data.body_linear_acceleration,
            data.body_linear_acceleration + 3 * body_count, Real{0});
  std::fill(data.body_angular_acceleration,
            data.body_angular_acceleration + 3 * body_count, Real{0});
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < body_count; ++b) {
    if (!fluid.body_dynamic[b])
      continue;
    Real force[3] = {0, 0, 0};
    Real torque[3] = {0, 0, 0};
    for (int64_t t = 0; t < fluid.force_thread_stride; ++t) {
      const int64_t base = fluid.bodyForceBase(b, t);
      for (int c = 0; c < 3; ++c) {
        force[c] += fluid.body_force[base + c];
        torque[c] += fluid.body_torque[base + c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      data.body_linear_acceleration[3 * b + c] =
          fluid.body_inv_mass[b] * force[c];
    }
    multiplyMatrixVector(fluid.body_world_inertia_inverse + 9 * b, torque,
                         data.body_angular_acceleration + 3 * b);
  }
}

void computeTrialBoundaryAccelerationSerial(const FluidModelView &fluid,
                                            const SimulationDataDFSPHView &data,
                                            bool dynamic_boundary) {
  const std::int64_t body_count = fluid.boundary_body_count;
  if (!dynamic_boundary || fluid.body_force == nullptr ||
      fluid.body_inv_mass == nullptr ||
      fluid.body_world_inertia_inverse == nullptr) {
    return;
  }
  std::fill_n(data.body_linear_acceleration, 3 * body_count, Real{0});
  std::fill_n(data.body_angular_acceleration, 3 * body_count, Real{0});
  for (std::int64_t body = 0; body < body_count; ++body) {
    if (!fluid.body_dynamic[body])
      continue;
    Real force[3] = {Real{0}, Real{0}, Real{0}};
    Real torque[3] = {Real{0}, Real{0}, Real{0}};
    for (std::int64_t thread = 0; thread < fluid.force_thread_stride;
         ++thread) {
      const std::int64_t base = fluid.bodyForceBase(body, thread);
      for (int component = 0; component < 3; ++component) {
        force[component] += fluid.body_force[base + component];
        torque[component] += fluid.body_torque[base + component];
      }
    }
    for (int component = 0; component < 3; ++component) {
      data.body_linear_acceleration[3 * body + component] =
          fluid.body_inv_mass[body] * force[component];
    }
    multiplyMatrixVector(fluid.body_world_inertia_inverse + 9 * body, torque,
                         data.body_angular_acceleration + 3 * body);
  }
}

// Computes the pressure acceleration for every fluid particle. When
// apply_boundary_forces is true and fluid.body_force/body_torque are provided,
// the reaction force -m_i*a_boundary is accumulated onto each dynamic rigid
// body at the boundary contact point (mirrors SPlisHSPlasH addForce in
// TimeStepDFSPH::computePressureAccel with applyBoundaryForces=true).
inline void computePressureAccelerationForParticle(
    const FluidModelView &fluid, const Real *pressure, Real *accel,
    bool accumulate_forces, int tid, int64_t i, Real *velocities_out,
    Real velocity_step) {
  Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
  if (fluid.active[i]) {
    const int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const int64_t row_count =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1] - row_begin;
    const Real *vg_row =
        fluid.neighborhood.fluid_volume_gradient + 3 * row_begin;
    const unsigned int *ids =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
#pragma omp simd reduction(+ : ax, ay, az)
    for (int64_t k = 0; k < row_count; ++k) {
      const int64_t j = static_cast<int64_t>(ids[k]);
      const Real *vg = vg_row + 3 * k;
      const Real coeff = -(pressure[i] + pressure[j]);
      ax += coeff * vg[0];
      ay += coeff * vg[1];
      az += coeff * vg[2];
    }
    const Real mi = fluid.density0 * fluid.volumes[i];
    const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
    for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
         ++boundary_index) {
      std::int64_t slot;
      std::int64_t body;
      if (!boundaryNeighbor(fluid, i, boundary_index, slot, body))
        continue;
      Real dx[3], grad[3];
      boundaryDisplacement(fluid, i, slot, dx);
      SimulationKernel::gradW(dx, fluid.support_radius, grad, fluid.sim2d);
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
        const Real *xj = fluid.boundary_positions + 3 * slot;
        const Real *c = fluid.body_position + 3 * body;
        const Real rx = xj[0] - c[0];
        const Real ry = xj[1] - c[1];
        const Real rz = xj[2] - c[2];
        const int64_t fbase = fluid.bodyForceBase(body, tid);
        fluid.body_force[fbase + 0] += fx;
        fluid.body_force[fbase + 1] += fy;
        fluid.body_force[fbase + 2] += fz;
        fluid.body_torque[fbase + 0] += ry * fz - rz * fy;
        fluid.body_torque[fbase + 1] += rz * fx - rx * fz;
        fluid.body_torque[fbase + 2] += rx * fy - ry * fx;
      }
    }
  }
  accel[3 * i + 0] = ax;
  accel[3 * i + 1] = ay;
  accel[3 * i + 2] = az;
  if (velocities_out != nullptr) {
    if (fluid.active[i]) {
      velocities_out[3 * i + 0] =
          fluid.velocities[3 * i + 0] + velocity_step * ax;
      velocities_out[3 * i + 1] =
          fluid.velocities[3 * i + 1] + velocity_step * ay;
      velocities_out[3 * i + 2] =
          fluid.sim2d ? Real{0}
                      : fluid.velocities[3 * i + 2] + velocity_step * az;
    }
  }
}

void computePressureAcceleration(const FluidModelView &fluid,
                                 const Real *pressure, Real *accel,
                                 bool apply_boundary_forces = false,
                                 Real *velocities_out = nullptr,
                                 Real velocity_step = Real{0}) {
  const int64_t n = fluid.active_count;
  const bool accumulate_forces = apply_boundary_forces &&
                                 fluid.body_force != nullptr &&
                                 fluid.body_torque != nullptr;
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    HAGELSLAG_GATHER_FOR
    for (int64_t i = 0; i < n; ++i) {
      computePressureAccelerationForParticle(fluid, pressure, accel,
                                             accumulate_forces, tid, i,
                                             velocities_out, velocity_step);
    }
  }
}

void computePressureAccelerationSerial(const FluidModelView &fluid,
                                       const Real *pressure, Real *acceleration,
                                       bool apply_boundary_forces = false,
                                       Real *velocities = nullptr,
                                       Real velocity_step = Real{0}) {
  const bool accumulate_forces = apply_boundary_forces &&
                                 fluid.body_force != nullptr &&
                                 fluid.body_torque != nullptr;
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    computePressureAccelerationForParticle(fluid, pressure, acceleration,
                                           accumulate_forces, 0, particle,
                                           velocities, velocity_step);
  }
}

Real computeDensityChangeForParticle(const FluidModelView &fluid,
                                     const Real *velocities,
                                     std::int64_t particle) {
  Real change = Real{0};
  if (!fluid.active[particle])
    return change;
  const std::int64_t row_begin =
      fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t row_end =
      fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
#pragma omp simd reduction(+ : change)
  for (std::int64_t edge = row_begin; edge < row_end; ++edge) {
    const std::int64_t neighbor = static_cast<std::int64_t>(
        fluid.neighborhood.fluid_neighbor_indices[edge]);
    const Real *volume_gradient =
        fluid.neighborhood.fluid_volume_gradient + 3 * edge;
    change += (velocities[3 * particle] - velocities[3 * neighbor]) *
                  volume_gradient[0] +
              (velocities[3 * particle + 1] - velocities[3 * neighbor + 1]) *
                  volume_gradient[1] +
              (velocities[3 * particle + 2] - velocities[3 * neighbor + 2]) *
                  volume_gradient[2];
  }
  const std::int64_t boundary_count = boundaryNeighborCount(fluid, particle);
  for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
       ++boundary_index) {
    std::int64_t boundary;
    std::int64_t body;
    if (!boundaryNeighbor(fluid, particle, boundary_index, boundary, body))
      continue;
    Real displacement[3];
    Real gradient[3];
    boundaryDisplacement(fluid, particle, boundary, displacement);
    SimulationKernel::gradW(displacement, fluid.support_radius, gradient,
                            fluid.sim2d);
    const Real *boundary_velocity =
        fluid.boundary_velocities == nullptr
            ? nullptr
            : fluid.boundary_velocities + 3 * boundary;
    for (int component = 0; component < 3; ++component) {
      const Real velocity =
          boundary_velocity == nullptr ? Real{0} : boundary_velocity[component];
      change += (velocities[3 * particle + component] - velocity) *
                fluid.boundary_volumes[boundary] * gradient[component];
    }
  }
  return change;
}

void computeDensityChange(const FluidModelView &fluid, const Real *velocities,
                          Real *out) {
  const int64_t n = fluid.active_count;
#pragma omp parallel for schedule(HAGELSLAG_GATHER_SCHEDULE) firstprivate(fluid)
  for (int64_t i = 0; i < n; ++i) {
    out[i] = computeDensityChangeForParticle(fluid, velocities, i);
  }
}

void computeDensityChangeSerial(const FluidModelView &fluid,
                                const Real *velocities, Real *density_change) {
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    density_change[particle] =
        computeDensityChangeForParticle(fluid, velocities, particle);
  }
}

Real computePressureOperator(const FluidModelView &fluid, const Real *accel,
                             const Real *body_linear_accel,
                             const Real *body_angular_accel, int64_t i) {
  Real value = Real{0};
  if (fluid.active[i]) {
    const int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const int64_t row_count =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1] - row_begin;
    const Real *vg_row =
        fluid.neighborhood.fluid_volume_gradient + 3 * row_begin;
    const unsigned int *ids =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
#pragma omp simd reduction(+ : value)
    for (int64_t k = 0; k < row_count; ++k) {
      const int64_t j = static_cast<int64_t>(ids[k]);
      const Real *vg = vg_row + 3 * k;
      value += (accel[3 * i + 0] - accel[3 * j + 0]) * vg[0] +
               (accel[3 * i + 1] - accel[3 * j + 1]) * vg[1] +
               (accel[3 * i + 2] - accel[3 * j + 2]) * vg[2];
    }
    const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
    for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
         ++boundary_index) {
      std::int64_t j;
      std::int64_t body;
      if (!boundaryNeighbor(fluid, i, boundary_index, j, body))
        continue;
      Real dx[3], grad[3];
      boundaryDisplacement(fluid, i, j, dx);
      SimulationKernel::gradW(dx, fluid.support_radius, grad, fluid.sim2d);
      const Real vg[3] = {
          fluid.boundary_volumes[j] * grad[0],
          fluid.boundary_volumes[j] * grad[1],
          fluid.boundary_volumes[j] * grad[2],
      };
      Real boundary_accel[3] = {0, 0, 0};
      if (body_linear_accel != nullptr && body_angular_accel != nullptr) {
        const Real *xj = fluid.boundary_positions + 3 * j;
        const Real *center = fluid.body_position + 3 * body;
        const Real r[3] = {xj[0] - center[0], xj[1] - center[1],
                           xj[2] - center[2]};
        Real angular_point[3];
        crossProduct(body_angular_accel + 3 * body, r, angular_point);
        for (int c = 0; c < 3; ++c) {
          boundary_accel[c] =
              body_linear_accel[3 * body + c] + angular_point[c];
        }
      }
      value += (accel[3 * i + 0] - boundary_accel[0]) * vg[0] +
               (accel[3 * i + 1] - boundary_accel[1]) * vg[1] +
               (accel[3 * i + 2] - boundary_accel[2]) * vg[2];
    }
  }
  return value;
}

bool prepareProjectionIteration(const FluidModelView &fluid,
                                const SimulationDataDFSPHView &data,
                                const Real *pressure,
                                Real *pressure_acceleration) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
  computePressureAcceleration(fluid, pressure, pressure_acceleration,
                              /*apply_boundary_forces=*/dynamic_boundary);
  computeTrialBoundaryAcceleration(fluid, data, dynamic_boundary);
  return dynamic_boundary;
}

void finishProjectionSolve(const FluidModelView &fluid,
                           const SimulationDataDFSPHView &data,
                           Real time_step_size, Real multiplier_scale,
                           Real *velocities, Real *pressure) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
  computePressureAcceleration(fluid, pressure, data.pressure_acceleration,
                              /*apply_boundary_forces=*/dynamic_boundary,
                              velocities, time_step_size);
#pragma omp parallel for schedule(static)
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    pressure[particle] = particle < fluid.active_count && fluid.active[particle]
                             ? pressure[particle] * multiplier_scale
                             : Real{0};
  }
}

void copyVectorFieldSerial(const Real *source, Real *destination,
                           std::int64_t particle_count) {
  if (source == destination)
    return;
  for (std::int64_t index = 0; index < 3 * particle_count; ++index) {
    destination[index] = source[index];
  }
}

bool prepareProjectionIterationSerial(const FluidModelView &fluid,
                                      const SimulationDataDFSPHView &data,
                                      const Real *pressure) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
  computePressureAccelerationSerial(fluid, pressure, data.pressure_acceleration,
                                    dynamic_boundary);
  computeTrialBoundaryAccelerationSerial(fluid, data, dynamic_boundary);
  return dynamic_boundary;
}

void finishProjectionSolveSerial(const FluidModelView &fluid,
                                 const SimulationDataDFSPHView &data,
                                 Real time_step_size, Real multiplier_scale,
                                 Real *velocities, Real *pressure) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
  computePressureAccelerationSerial(fluid, pressure, data.pressure_acceleration,
                                    dynamic_boundary, velocities,
                                    time_step_size);
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    pressure[particle] = particle < fluid.active_count && fluid.active[particle]
                             ? pressure[particle] * multiplier_scale
                             : Real{0};
  }
}

} // namespace dfsph_detail
} // namespace hagelslag
