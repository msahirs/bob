#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"
#include "hagelslag/solvers/dfsph/_projection_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace dfsph_detail {

inline void crossProduct(const Real *a, const Real *b, Real *result) {
  result[0] = a[1] * b[2] - a[2] * b[1];
  result[1] = a[2] * b[0] - a[0] * b[2];
  result[2] = a[0] * b[1] - a[1] * b[0];
}

void clearBoundaryForces(const FluidModelView &fluid) {
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr)
    return;
  const int64_t count = fluid.boundary_body_count * fluid.force_thread_stride *
                        fluid.force_slot_reals;
#pragma omp parallel for schedule(static)
  for (int64_t index = 0; index < count; ++index) {
    fluid.body_force[index] = Real{0};
    fluid.body_torque[index] = Real{0};
  }
}

bool hasDynamicBoundary(const FluidModelView &fluid) {
  if (fluid.body_dynamic == nullptr || fluid.body_force == nullptr)
    return false;
  for (int64_t b = 0; b < fluid.boundary_body_count; ++b) {
    if (fluid.body_dynamic[b])
      return true;
  }
  return false;
}

// Computes the pressure acceleration for every fluid particle. When
// apply_boundary_forces is true and fluid.body_force/body_torque are provided,
// the reaction force -m_i*a_boundary is accumulated onto each dynamic rigid
// body at the boundary contact point (mirrors SPlisHSPlasH addForce in
// TimeStepDFSPH::computePressureAccel with applyBoundaryForces=true).
void computePressureAccelerationForParticle(
    const FluidModelView &fluid, const Real *pressure, Real *accel,
    bool accumulate_forces, int64_t particle, int thread_index,
    Real *velocities_out, Real velocity_step) {
  Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
  if (fluid.active[particle]) {
    const int64_t row_begin =
        fluid.neighborhood.fluid_neighbor_offsets[particle];
    const int64_t row_count =
        fluid.neighborhood.fluid_neighbor_offsets[particle + 1] - row_begin;
    const unsigned int *ids =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
    // gradW is parallel to dx, so the cached V_j * g(q) scalar plus the
    // displacement reproduces V_j * gradW exactly at a third of the streamed
    // bytes. The 3-vector cache is 24 B/edge and is re-read by every solve
    // sweep, which saturates the memory path well before the cores saturate;
    // see NeighborhoodData::fluid_volume_gradient_scale.
    const Real *scale_row =
        fluid.neighborhood.fluid_volume_gradient_scale != nullptr
            ? fluid.neighborhood.fluid_volume_gradient_scale + row_begin
            : nullptr;
    if (scale_row != nullptr) {
      const Real xi = fluid.positions[3 * particle + 0];
      const Real yi = fluid.positions[3 * particle + 1];
      const Real zi = fluid.positions[3 * particle + 2];
#pragma omp simd reduction(+ : ax, ay, az)
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real coeff = -(pressure[particle] + pressure[j]) * scale_row[k];
        ax += coeff * (xi - fluid.positions[3 * j + 0]);
        ay += coeff * (yi - fluid.positions[3 * j + 1]);
        az += coeff * (zi - fluid.positions[3 * j + 2]);
      }
    } else {
      const Real *vg_row =
          fluid.neighborhood.fluid_volume_gradient + 3 * row_begin;
#pragma omp simd reduction(+ : ax, ay, az)
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real *vg = vg_row + 3 * k;
        const Real coeff = -(pressure[particle] + pressure[j]);
        ax += coeff * vg[0];
        ay += coeff * vg[1];
        az += coeff * vg[2];
      }
    }
    const Real mi = fluid.density0 * fluid.volumes[particle];
    const std::int64_t boundary_count = boundaryNeighborCount(fluid, particle);
    for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
         ++boundary_index) {
      std::int64_t slot;
      std::int64_t body;
      if (!boundaryNeighbor(fluid, particle, boundary_index, slot, body))
        continue;
      Real grad_storage[3];
      // Sec. 5.1, Eq. (32) -> Eq. (34): the boundary pressure force is the one
      // term the correction replaces, V_k grad W_ik -> grad Phi_k(x_i). Null
      // whenever the correction is off, which falls through to the plain
      // cache below.
      const Real *volume_gradient =
          correctedBoundaryVolumeGradient(fluid, particle, boundary_index, slot);
      if (volume_gradient == nullptr)
        volume_gradient =
            boundaryVolumeGradient(fluid, particle, boundary_index, slot);
      if (volume_gradient == nullptr) {
        Real dx[3];
        boundaryDisplacement(fluid, particle, slot, dx);
        SimulationKernel::gradW(dx, fluid.support_radius, grad_storage,
                                fluid.sim2d, fluid.kernel_method);
        for (int c = 0; c < 3; ++c)
          grad_storage[c] *= fluid.boundary_volumes[slot];
        volume_gradient = grad_storage;
      }
      const Real coeff = -fluid.boundary_pressure_weight * pressure[particle];
      const Real abx = coeff * volume_gradient[0];
      const Real aby = coeff * volume_gradient[1];
      const Real abz = coeff * volume_gradient[2];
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
        const int64_t fbase = fluid.bodyForceBase(body, thread_index);
        fluid.body_force[fbase + 0] += fx;
        fluid.body_force[fbase + 1] += fy;
        fluid.body_force[fbase + 2] += fz;
        fluid.body_torque[fbase + 0] += ry * fz - rz * fy;
        fluid.body_torque[fbase + 1] += rz * fx - rx * fz;
        fluid.body_torque[fbase + 2] += rx * fy - ry * fx;
      }
    }
  }
  accel[3 * particle + 0] = ax;
  accel[3 * particle + 1] = ay;
  accel[3 * particle + 2] = az;
  if (velocities_out != nullptr) {
    if (fluid.active[particle]) {
      velocities_out[3 * particle + 0] =
          fluid.velocities[3 * particle + 0] + velocity_step * ax;
      velocities_out[3 * particle + 1] =
          fluid.velocities[3 * particle + 1] + velocity_step * ay;
      velocities_out[3 * particle + 2] =
          fluid.sim2d ? Real{0}
                      : fluid.velocities[3 * particle + 2] + velocity_step * az;
    }
  }
}

void computeProjectionAccelerationForParticle(const FluidModelView &fluid,
                                              const Real *pressure,
                                              Real *pressure_acceleration,
                                              std::int64_t particle) {
  computePressureAccelerationForParticle(
      fluid, pressure, pressure_acceleration, false, particle, 0, nullptr,
      Real{0});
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
    const int thread_index = omp_get_thread_num();
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, n);
    for (int64_t i = range.begin; i < range.end; ++i) {
      computePressureAccelerationForParticle(fluid, pressure, accel,
                                             accumulate_forces, i, thread_index,
                                             velocities_out, velocity_step);
    }
  }
}

void computePressureAccelerationReplay(const FluidModelView &fluid,
                                       const Real *pressure, Real *acceleration,
                                       bool apply_boundary_forces = false,
                                       Real *velocities = nullptr,
                                       Real velocity_step = Real{0}) {
  const bool accumulate_forces = apply_boundary_forces &&
                                 fluid.body_force != nullptr &&
                                 fluid.body_torque != nullptr;
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    computePressureAccelerationForParticle(fluid, pressure, acceleration,
                                           accumulate_forces, particle, 0,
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
  // See NeighborhoodData::fluid_volume_gradient_scale.
  const Real *scale_row =
      fluid.neighborhood.fluid_volume_gradient_scale != nullptr
          ? fluid.neighborhood.fluid_volume_gradient_scale
          : nullptr;
  if (scale_row != nullptr) {
    const Real xi = fluid.positions[3 * particle + 0];
    const Real yi = fluid.positions[3 * particle + 1];
    const Real zi = fluid.positions[3 * particle + 2];
#pragma omp simd reduction(+ : change)
    for (std::int64_t edge = row_begin; edge < row_end; ++edge) {
      const std::int64_t neighbor = static_cast<std::int64_t>(
          fluid.neighborhood.fluid_neighbor_indices[edge]);
      change += scale_row[edge] *
                ((velocities[3 * particle] - velocities[3 * neighbor]) *
                     (xi - fluid.positions[3 * neighbor + 0]) +
                 (velocities[3 * particle + 1] - velocities[3 * neighbor + 1]) *
                     (yi - fluid.positions[3 * neighbor + 1]) +
                 (velocities[3 * particle + 2] - velocities[3 * neighbor + 2]) *
                     (zi - fluid.positions[3 * neighbor + 2]));
    }
  } else {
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
  }
  const std::int64_t boundary_count = boundaryNeighborCount(fluid, particle);
  for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
       ++boundary_index) {
    std::int64_t boundary;
    std::int64_t body;
    if (!boundaryNeighbor(fluid, particle, boundary_index, boundary, body))
      continue;
    // updateDensityAndFactor has already materialized V_b * grad W for this
    // fixed contact. The density-change predictor is the time derivative of
    // that same density sum, so consuming the cache avoids reevaluating the
    // kernel before both projection solves.
    const Real *volume_gradient =
        boundaryVolumeGradient(fluid, particle, boundary_index, boundary);
    const Real *boundary_velocity =
        fluid.boundary_velocities == nullptr
            ? nullptr
            : fluid.boundary_velocities + 3 * boundary;
    for (int component = 0; component < 3; ++component) {
      const Real velocity =
          boundary_velocity == nullptr ? Real{0} : boundary_velocity[component];
      change += fluid.boundary_pressure_weight *
                (velocities[3 * particle + component] - velocity) *
                volume_gradient[component];
    }
  }
  return change;
}

void computeDensityChange(const FluidModelView &fluid, const Real *velocities,
                          Real *out) {
  const int64_t n = fluid.active_count;
#pragma omp parallel firstprivate(fluid)
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, n);
    for (int64_t i = range.begin; i < range.end; ++i)
      out[i] = computeDensityChangeForParticle(fluid, velocities, i);
  }
}

void computeDensityChangeReplay(const FluidModelView &fluid,
                                const Real *velocities, Real *density_change) {
  for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
    density_change[particle] =
        computeDensityChangeForParticle(fluid, velocities, particle);
  }
}

Real computePressureOperator(const FluidModelView &fluid, const Real *accel,
                             int64_t i) {
  Real value = Real{0};
  if (fluid.active[i]) {
    const int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const int64_t row_count =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1] - row_begin;
    const unsigned int *ids =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
    // See computePressureAccelerationForParticle above.
    const Real *scale_row =
        fluid.neighborhood.fluid_volume_gradient_scale != nullptr
            ? fluid.neighborhood.fluid_volume_gradient_scale + row_begin
            : nullptr;
    if (scale_row != nullptr) {
      const Real xi = fluid.positions[3 * i + 0];
      const Real yi = fluid.positions[3 * i + 1];
      const Real zi = fluid.positions[3 * i + 2];
#pragma omp simd reduction(+ : value)
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        value += scale_row[k] *
                 ((accel[3 * i + 0] - accel[3 * j + 0]) *
                      (xi - fluid.positions[3 * j + 0]) +
                  (accel[3 * i + 1] - accel[3 * j + 1]) *
                      (yi - fluid.positions[3 * j + 1]) +
                  (accel[3 * i + 2] - accel[3 * j + 2]) *
                      (zi - fluid.positions[3 * j + 2]));
      }
    } else {
      const Real *vg_row =
          fluid.neighborhood.fluid_volume_gradient + 3 * row_begin;
#pragma omp simd reduction(+ : value)
      for (int64_t k = 0; k < row_count; ++k) {
        const int64_t j = static_cast<int64_t>(ids[k]);
        const Real *vg = vg_row + 3 * k;
        value += (accel[3 * i + 0] - accel[3 * j + 0]) * vg[0] +
                 (accel[3 * i + 1] - accel[3 * j + 1]) * vg[1] +
                 (accel[3 * i + 2] - accel[3 * j + 2]) * vg[2];
      }
    }
    const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
    for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
         ++boundary_index) {
      std::int64_t j;
      std::int64_t body;
      if (!boundaryNeighbor(fluid, i, boundary_index, j, body))
        continue;
      Real grad_storage[3];
      const Real *cached = boundaryVolumeGradient(fluid, i, boundary_index, j);
      if (cached == nullptr) {
        Real dx[3];
        boundaryDisplacement(fluid, i, j, dx);
        SimulationKernel::gradW(dx, fluid.support_radius, grad_storage,
                                fluid.sim2d, fluid.kernel_method);
        for (int c = 0; c < 3; ++c)
          grad_storage[c] *= fluid.boundary_volumes[j];
        cached = grad_storage;
      }
      const Real weight = fluid.boundary_pressure_weight;
      const Real vg[3] = {weight * cached[0], weight * cached[1],
                          weight * cached[2]};
      value += accel[3 * i + 0] * vg[0] + accel[3 * i + 1] * vg[1] +
               accel[3 * i + 2] * vg[2];
    }
  }
  return value;
}

void finishProjectionSolve(const FluidModelView &fluid,
                           const SimulationDataDFSPHView &data,
                           Real time_step_size, Real multiplier_scale,
                           Real *velocities, Real *pressure) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
#pragma omp parallel firstprivate(fluid)
  {
    const int thread_index = omp_get_thread_num();
    const ParticleRange range = neighborBalancedParticleRange(
        fluid.neighborhood, fluid.active_count);
    for (std::int64_t particle = range.begin; particle < range.end; ++particle) {
      computePressureAccelerationForParticle(
          fluid, pressure, data.pressure_acceleration, dynamic_boundary,
          particle, thread_index, velocities, time_step_size);
    }
    // Every pressure acceleration must read the old multipliers before any
    // thread rescales them for warm starting the next timestep.
#pragma omp barrier
#pragma omp for schedule(static)
    for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
      const bool active =
          particle < fluid.active_count && fluid.active[particle];
      pressure[particle] =
          active ? pressure[particle] * multiplier_scale : Real{0};
      if (!active) {
        velocities[3 * particle + 0] = fluid.velocities[3 * particle + 0];
        velocities[3 * particle + 1] = fluid.velocities[3 * particle + 1];
        velocities[3 * particle + 2] = fluid.velocities[3 * particle + 2];
      }
    }
  }
}

void prepareProjectionIterationReplay(const FluidModelView &fluid,
                                      const Real *pressure,
                                      Real *pressure_acceleration) {
  computePressureAccelerationReplay(fluid, pressure, pressure_acceleration,
                                    false);
}

void finishProjectionSolveReplay(const FluidModelView &fluid,
                                 const SimulationDataDFSPHView &data,
                                 Real time_step_size, Real multiplier_scale,
                                 Real *velocities, Real *pressure) {
  const bool dynamic_boundary = hasDynamicBoundary(fluid);
  if (dynamic_boundary)
    clearBoundaryForces(fluid);
  computePressureAccelerationReplay(fluid, pressure, data.pressure_acceleration,
                                    dynamic_boundary, velocities,
                                    time_step_size);
  for (std::int64_t particle = 0; particle < fluid.capacity; ++particle) {
    const bool active = particle < fluid.active_count && fluid.active[particle];
    pressure[particle] =
        active ? pressure[particle] * multiplier_scale : Real{0};
    if (!active) {
      velocities[3 * particle + 0] = fluid.velocities[3 * particle + 0];
      velocities[3 * particle + 1] = fluid.velocities[3 * particle + 1];
      velocities[3 * particle + 2] = fluid.velocities[3 * particle + 2];
    }
  }
}

} // namespace dfsph_detail
} // namespace hagelslag
