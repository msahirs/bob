#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

struct ParallelLoop {
  template <class Function> void particles(std::int64_t count, Function fn) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i)
      fn(i, omp_get_thread_num());
  }

  Real absoluteSum(const Real *values, std::int64_t count) const {
    Real sum = Real{0};
#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (std::int64_t index = 0; index < count; ++index)
      sum += std::fabs(values[index]);
    return sum;
  }
};

struct DifferentiableLoop {
  template <class Function> void particles(std::int64_t count, Function fn) {
    for (std::int64_t i = 0; i < count; ++i)
      fn(i, 0);
  }

  Real absoluteSum(const Real *values, std::int64_t count) const {
    Real sum = Real{0};
    for (std::int64_t index = 0; index < count; ++index)
      sum += std::fabs(values[index]);
    return sum;
  }
};

inline void strainGradient(const Real *gradient, Real *matrix) {
  std::fill_n(matrix, 18, Real{0});
  matrix[0] = Real{2} * gradient[0];
  matrix[4] = Real{2} * gradient[1];
  matrix[8] = Real{2} * gradient[2];
  matrix[9] = gradient[1];
  matrix[10] = gradient[0];
  matrix[12] = gradient[2];
  matrix[14] = gradient[0];
  matrix[16] = gradient[2];
  matrix[17] = gradient[1];
}

// A*B^T for the sparse 6x3 strain-gradient matrices. Keeping the exact dense
// result here makes the implementation dimension-neutral and matches the
// optimized expression in SPlisHSPlasH Viscosity_Bender2017.h.
inline void addGradientProduct(const Real *a, const Real *b, Real *result) {
  for (int row = 0; row < 6; ++row) {
    for (int column = 0; column < 6; ++column) {
      Real value = Real{0};
      for (int component = 0; component < 3; ++component)
        value += a[3 * row + component] * b[3 * column + component];
      result[6 * row + column] += value;
    }
  }
}

inline bool inverse6x6(const Real *matrix, Real *inverse) {
  Real augmented[6][12];
  Real determinant = Real{1};
  for (int row = 0; row < 6; ++row) {
    for (int column = 0; column < 6; ++column)
      augmented[row][column] = matrix[6 * row + column];
    for (int column = 0; column < 6; ++column)
      augmented[row][6 + column] = row == column ? Real{1} : Real{0};
  }
  for (int column = 0; column < 6; ++column) {
    int pivot = column;
    for (int row = column + 1; row < 6; ++row) {
      if (std::fabs(augmented[row][column]) >
          std::fabs(augmented[pivot][column]))
        pivot = row;
    }
    if (pivot != column) {
      for (int entry = 0; entry < 12; ++entry)
        std::swap(augmented[pivot][entry], augmented[column][entry]);
      determinant = -determinant;
    }
    const Real diagonal = augmented[column][column];
    determinant *= diagonal;
    if (diagonal == Real{0})
      return false;
    const Real inverse_diagonal = Real{1} / diagonal;
    for (int entry = 0; entry < 12; ++entry)
      augmented[column][entry] *= inverse_diagonal;
    for (int row = 0; row < 6; ++row) {
      if (row == column)
        continue;
      const Real scale = augmented[row][column];
      for (int entry = 0; entry < 12; ++entry)
        augmented[row][entry] -= scale * augmented[column][entry];
    }
  }
  if (std::fabs(determinant) < Real{1.0e-6})
    return false;
  for (int row = 0; row < 6; ++row)
    for (int column = 0; column < 6; ++column)
      inverse[6 * row + column] = augmented[row][6 + column];
  return true;
}

inline void addStrainRate(const Real *velocity_difference, const Real *gradient,
                          Real mass, Real *strain) {
  strain[0] += Real{2} * mass * velocity_difference[0] * gradient[0];
  strain[1] += Real{2} * mass * velocity_difference[1] * gradient[1];
  strain[2] += Real{2} * mass * velocity_difference[2] * gradient[2];
  strain[3] += mass * (velocity_difference[0] * gradient[1] +
                       velocity_difference[1] * gradient[0]);
  strain[4] += mass * (velocity_difference[0] * gradient[2] +
                       velocity_difference[2] * gradient[0]);
  strain[5] += mass * (velocity_difference[1] * gradient[2] +
                       velocity_difference[2] * gradient[1]);
}

template <class Loop>
std::int64_t applyWith(const FluidModelView &fluid,
                       const SimulationParameters &parameters,
                       Real time_step_size, Real *accelerations, Real *target,
                       Real *factors, Real *multipliers, Loop loop) {
  const std::int64_t count = fluid.active_count;
  loop.particles(count, [&](std::int64_t i, int) {
    Real factor[36] = {};
    Real local_gradient[18] = {};
    const Real inverse_density = Real{1} / fluid.densities[i];
    const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      Real displacement[3], gradient[3], neighbor_gradient[18];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      SimulationKernel::gradW(displacement, fluid.support_radius, gradient,
                              fluid.sim2d, fluid.kernel_method);
      strainGradient(gradient, neighbor_gradient);
      const Real mass = fluid.density0 * fluid.volumes[j];
      const Real scale = Real{0.5} * inverse_density * mass;
      for (int entry = 0; entry < 18; ++entry) {
        neighbor_gradient[entry] *= scale;
        local_gradient[entry] -= neighbor_gradient[entry];
      }
      Real left[18];
      for (int entry = 0; entry < 18; ++entry)
        left[entry] = inverse_density * neighbor_gradient[entry];
      addGradientProduct(left, neighbor_gradient, factor);
    }
    Real left[18];
    for (int entry = 0; entry < 18; ++entry)
      left[entry] = inverse_density * local_gradient[entry];
    addGradientProduct(left, local_gradient, factor);

    Real diagonal_inverse[6];
    Real preconditioned[36];
    for (int row = 0; row < 6; ++row) {
      diagonal_inverse[row] = std::fabs(factor[6 * row + row]) < Real{1.0e-6}
                                  ? Real{1}
                                  : Real{1} / factor[6 * row + row];
      for (int column = 0; column < 6; ++column)
        preconditioned[6 * row + column] =
            diagonal_inverse[row] * factor[6 * row + column];
    }
    Real inverse[36];
    if (!inverse6x6(preconditioned, inverse))
      std::fill_n(inverse, 36, Real{0});
    for (int row = 0; row < 6; ++row)
      for (int column = 0; column < 6; ++column)
        factors[36 * i + 6 * row + column] =
            inverse[6 * row + column] * diagonal_inverse[column];

    Real strain[6] = {};
#pragma omp simd reduction(+ : strain[:6])
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      const Real velocity_difference[3] = {
          fluid.velocities[3 * j] - fluid.velocities[3 * i],
          fluid.velocities[3 * j + 1] - fluid.velocities[3 * i + 1],
          fluid.velocities[3 * j + 2] - fluid.velocities[3 * i + 2]};
      const Real *volume_gradient =
          fluid.neighborhood.fluid_volume_gradient + 3 * edge;
      const Real gradient[3] = {volume_gradient[0] / fluid.volumes[j],
                                volume_gradient[1] / fluid.volumes[j],
                                volume_gradient[2] / fluid.volumes[j]};
      addStrainRate(velocity_difference, gradient,
                    fluid.density0 * fluid.volumes[j], strain);
    }
    const Real target_scale =
        Real{0.5} * inverse_density * (Real{1} - parameters.viscosity);
    for (int component = 0; component < 6; ++component)
      target[6 * i + component] = target_scale * strain[component];
  });

  std::int64_t iteration = 0;
  while (iteration < parameters.maximum_viscosity_iterations) {
    loop.particles(count, [&](std::int64_t i, int) {
      Real constraint[6] = {};
      const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
      const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
#pragma omp simd reduction(+ : constraint[:6])
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        const Real velocity_difference[3] = {
            fluid.velocities[3 * j] + time_step_size * accelerations[3 * j] -
                fluid.velocities[3 * i] - time_step_size * accelerations[3 * i],
            fluid.velocities[3 * j + 1] +
                time_step_size * accelerations[3 * j + 1] -
                fluid.velocities[3 * i + 1] -
                time_step_size * accelerations[3 * i + 1],
            fluid.velocities[3 * j + 2] +
                time_step_size * accelerations[3 * j + 2] -
                fluid.velocities[3 * i + 2] -
                time_step_size * accelerations[3 * i + 2]};
        const Real *volume_gradient =
            fluid.neighborhood.fluid_volume_gradient + 3 * edge;
        const Real gradient[3] = {volume_gradient[0] / fluid.volumes[j],
                                  volume_gradient[1] / fluid.volumes[j],
                                  volume_gradient[2] / fluid.volumes[j]};
        addStrainRate(velocity_difference, gradient,
                      fluid.density0 * fluid.volumes[j], constraint);
      }
      for (int component = 0; component < 6; ++component) {
        constraint[component] =
            Real{0.5} / fluid.densities[i] * constraint[component] -
            target[6 * i + component];
        multipliers[6 * i + component] = constraint[component];
      }
    });
    const Real total_error = loop.absoluteSum(multipliers, 6 * count);
    loop.particles(count, [&](std::int64_t i, int) {
      Real solution[6] = {};
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
          solution[row] -=
              factors[36 * i + 6 * row + column] * multipliers[6 * i + column];
      std::copy_n(solution, 6, multipliers + 6 * i);
    });
    loop.particles(count, [&](std::int64_t i, int) {
      Real velocity_change[3] = {};
      const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
      const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
#pragma omp simd reduction(+ : velocity_change[:3])
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        const Real *volume_gradient =
            fluid.neighborhood.fluid_volume_gradient + 3 * edge;
        const Real gradient[3] = {volume_gradient[0] / fluid.volumes[j],
                                  volume_gradient[1] / fluid.volumes[j],
                                  volume_gradient[2] / fluid.volumes[j]};
        Real gradient_transpose[18];
        strainGradient(gradient, gradient_transpose);
        const Real mass_j = fluid.density0 * fluid.volumes[j];
        Real lambda_sum[6];
        for (int component = 0; component < 6; ++component) {
          lambda_sum[component] =
              mass_j / (fluid.densities[i] * fluid.densities[i]) *
                  multipliers[6 * i + component] +
              mass_j / (fluid.densities[j] * fluid.densities[j]) *
                  multipliers[6 * j + component];
        }
        for (int component = 0; component < 3; ++component)
          for (int strain_component = 0; strain_component < 6;
               ++strain_component)
            velocity_change[component] -=
                mass_j * Real{0.5} *
                gradient_transpose[3 * strain_component + component] *
                lambda_sum[strain_component];
      }
      for (int component = 0; component < 3; ++component)
        accelerations[3 * i + component] +=
            velocity_change[component] / time_step_size;
    });
    ++iteration;
    if (total_error / (Real{6} * static_cast<Real>(count)) <
        parameters.maximum_viscosity_error)
      break;
  }

  // Boundary XSPH friction, exactly as Viscosity_Bender2017::step().
  loop.particles(count, [&](std::int64_t i, int thread) {
    const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
    for (std::int64_t ordinal = 0; ordinal < boundary_count; ++ordinal) {
      std::int64_t slot, body;
      if (!boundaryNeighbor(fluid, i, ordinal, slot, body))
        continue;
      Real dx[3];
      boundaryDisplacement(fluid, i, slot, dx);
      const Real kernel = SimulationKernel::W(
          std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]),
          fluid.support_radius, fluid.sim2d, fluid.kernel_method);
      const Real coefficient = -Real{0.1} * parameters.viscosity *
                               fluid.density0 * fluid.boundary_volumes[slot] /
                               (time_step_size * fluid.densities[i]) * kernel;
      Real boundary_acceleration[3];
      for (int component = 0; component < 3; ++component) {
        const Real viscous_velocity =
            fluid.velocities[3 * i + component] +
            time_step_size * (accelerations[3 * i + component] -
                              parameters.gravity[component]);
        boundary_acceleration[component] =
            coefficient * (viscous_velocity -
                           fluid.boundary_velocities[3 * slot + component]);
        accelerations[3 * i + component] += boundary_acceleration[component];
      }
      if (fluid.body_force != nullptr && fluid.body_dynamic[body]) {
        const Real mass_i = fluid.density0 * fluid.volumes[i];
        const Real force[3] = {-mass_i * boundary_acceleration[0],
                               -mass_i * boundary_acceleration[1],
                               -mass_i * boundary_acceleration[2]};
        const Real *center = fluid.body_position + 3 * body;
        const Real *point = fluid.boundary_positions + 3 * slot;
        const Real arm[3] = {point[0] - center[0], point[1] - center[1],
                             point[2] - center[2]};
        const std::int64_t base = fluid.bodyForceBase(body, thread);
        for (int component = 0; component < 3; ++component)
          fluid.body_force[base + component] += force[component];
        fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
        fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
        fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
      }
    }
  });
  return iteration;
}

} // namespace

void ViscosityBender2017State::resize(std::int64_t particle_count) {
  target_strain_rates_.resize(6 * particle_count);
  viscosity_factors_.resize(36 * particle_count);
  viscosity_multipliers_.resize(6 * particle_count);
}

std::int64_t applyViscosityBender2017(const FluidModelView &fluid,
                                      const SimulationParameters &parameters,
                                      Real time_step_size, Real *accelerations,
                                      Real *target_strain_rates,
                                      Real *viscosity_factors,
                                      Real *viscosity_multipliers) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   target_strain_rates, viscosity_factors,
                   viscosity_multipliers, ParallelLoop{});
}

std::int64_t applyViscosityBender2017Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations, Real *target_strain_rates,
    Real *viscosity_factors, Real *viscosity_multipliers) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   target_strain_rates, viscosity_factors,
                   viscosity_multipliers, DifferentiableLoop{});
}

} // namespace hagelslag
