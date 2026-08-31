#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_gradient_correction.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

// gradPhi_j(x_i) (Eq. 39): the constraint gradient of particle `centre`'s own
// strain-rate row, evaluated with that particle's matrix J_centre. `disp` is
// x_centre - x_other. Falls back to the plain gradW when the correction is
// off, so every uncorrected result is bit-identical to before.
//
// Which particle's matrix belongs in a given term follows from which
// constraint the term differentiates, not from which particle's loop it is
// written in (see the impulse loop below): dC_i/dv_j uses J_i, dC_j/dv_i uses
// J_j. Uncorrected the two coincide up to sign because gradW_ij = -gradW_ji;
// corrected they do not, because J_i != J_j.
inline void viscosityGradient(const FluidModelView &fluid, std::int64_t centre,
                              const Real *disp, Real *out) {
  if (!fluid.gradient_correction_enabled ||
      fluid.gradient_correction_matrices == nullptr) {
    SimulationKernel::gradW(disp, fluid.support_radius, out, fluid.sim2d,
                            fluid.kernel_method);
    return;
  }
  const Real distance = std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] +
                                  disp[2] * disp[2]);
  const Real kernel_value = SimulationKernel::W(
      distance, fluid.support_radius, fluid.sim2d, fluid.kernel_method);
  // Bender2017 sums its strain rate with the particle mass m_j, not the SPH
  // volume m_j/rho_j, so the matching matrix is the rest-volume one -- see
  // kCorrectionRest. Pairing it with Eq. 30's m_j/rho_j matrix instead
  // leaves a ~3% residual ghost force on a rigid rotation rather than zero.
  correctedShapeGradient(
      correctionMatrix(fluid.gradient_correction_matrices, centre,
                       kCorrectionRest),
      disp, kernel_value, out);
}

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
                       Real *factors, Real *multipliers,
                       Real *velocity_estimate, Loop loop) {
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
      viscosityGradient(fluid, i, displacement, gradient);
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
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      const Real velocity_difference[3] = {
          fluid.velocities[3 * j] - fluid.velocities[3 * i],
          fluid.velocities[3 * j + 1] - fluid.velocities[3 * i + 1],
          fluid.velocities[3 * j + 2] - fluid.velocities[3 * i + 2]};
      Real displacement[3], gradient[3];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      viscosityGradient(fluid, i, displacement, gradient);
      addStrainRate(velocity_difference, gradient,
                    fluid.density0 * fluid.volumes[j], strain);
    }
    const Real target_scale =
        Real{0.5} * inverse_density * (Real{1} - parameters.viscosity);
    for (int component = 0; component < 6; ++component)
      target[6 * i + component] = target_scale * strain[component];
  });

  // Running velocity estimate the PCG iteration refines in place, matching
  // SPlisHSPlasH Viscosity_Bender2017::step()'s `vi -= impulse`: each
  // iteration's residual and impulse are computed from the velocity the
  // *previous* iteration already produced, so the loop converges to a fixed
  // point. accelerations[] is not that state -- it is only integrated into
  // the particle's actual velocity once per time step, after every
  // non-pressure force has run -- so accumulating each iteration's impulse
  // into accelerations directly (and then feeding the full accumulation back
  // into the next iteration's residual) would apply roughly iteration_count
  // times too much correction instead of converging.
  loop.particles(count, [&](std::int64_t i, int) {
    velocity_estimate[3 * i + 0] = fluid.velocities[3 * i + 0];
    velocity_estimate[3 * i + 1] = fluid.velocities[3 * i + 1];
    velocity_estimate[3 * i + 2] = fluid.velocities[3 * i + 2];
  });

  std::int64_t iteration = 0;
  while (iteration < parameters.maximum_viscosity_iterations) {
    loop.particles(count, [&](std::int64_t i, int) {
      Real constraint[6] = {};
      const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
      const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        const Real velocity_difference[3] = {
            velocity_estimate[3 * j + 0] - velocity_estimate[3 * i + 0],
            velocity_estimate[3 * j + 1] - velocity_estimate[3 * i + 1],
            velocity_estimate[3 * j + 2] - velocity_estimate[3 * i + 2]};
        Real displacement[3], gradient[3];
        hagelslag::displacement(fluid.positions, i, j, displacement);
        viscosityGradient(fluid, i, displacement, gradient);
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
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        Real displacement[3];
        hagelslag::displacement(fluid.positions, i, j, displacement);

        // The impulse carries two different constraints' gradients, and with
        // a corrected kernel they are no longer the same vector up to sign:
        //   lambda_i term is dC_i/dv_i -> gradPhi_j(x_i), matrix J_i
        //   lambda_j term is dC_j/dv_i -> gradPhi_i(x_j), matrix J_j
        // Using J_i for both would break the equal-and-opposite pairing
        // between particle i's and particle j's impulses, which is what makes
        // this force conserve linear and angular momentum (the paper's
        // symmetric formula, Eq. 16). Uncorrected, gradient_j is exactly
        // -gradW_ij, so `own` and `neighbor` below are identical and this
        // reduces to the single-gradient form bit for bit.
        Real gradient_own[3];
        viscosityGradient(fluid, i, displacement, gradient_own);
        const Real reversed[3] = {-displacement[0], -displacement[1],
                                  -displacement[2]};
        Real gradient_at_neighbor[3];
        viscosityGradient(fluid, j, reversed, gradient_at_neighbor);
        const Real gradient_neighbor[3] = {-gradient_at_neighbor[0],
                                           -gradient_at_neighbor[1],
                                           -gradient_at_neighbor[2]};

        Real transpose_own[18];
        Real transpose_neighbor[18];
        strainGradient(gradient_own, transpose_own);
        strainGradient(gradient_neighbor, transpose_neighbor);

        const Real mass_j = fluid.density0 * fluid.volumes[j];
        const Real weight_own =
            mass_j / (fluid.densities[i] * fluid.densities[i]);
        const Real weight_neighbor =
            mass_j / (fluid.densities[j] * fluid.densities[j]);
        for (int component = 0; component < 3; ++component) {
          for (int strain_component = 0; strain_component < 6;
               ++strain_component) {
            velocity_change[component] -=
                mass_j * Real{0.5} *
                (transpose_own[3 * strain_component + component] * weight_own *
                     multipliers[6 * i + strain_component] +
                 transpose_neighbor[3 * strain_component + component] *
                     weight_neighbor * multipliers[6 * j + strain_component]);
          }
        }
      }
      for (int component = 0; component < 3; ++component)
        velocity_estimate[3 * i + component] += velocity_change[component];
    });
    ++iteration;
    if (total_error / (Real{6} * static_cast<Real>(count)) <
        parameters.maximum_viscosity_error)
      break;
  }

  loop.particles(count, [&](std::int64_t i, int) {
    for (int component = 0; component < 3; ++component)
      accelerations[3 * i + component] +=
          (velocity_estimate[3 * i + component] -
           fluid.velocities[3 * i + component]) /
          time_step_size;
  });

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
  velocity_estimate_.resize(3 * particle_count);
}

std::int64_t applyViscosityBender2017(const FluidModelView &fluid,
                                      const SimulationParameters &parameters,
                                      Real time_step_size, Real *accelerations,
                                      Real *target_strain_rates,
                                      Real *viscosity_factors,
                                      Real *viscosity_multipliers,
                                      Real *velocity_estimate) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   target_strain_rates, viscosity_factors,
                   viscosity_multipliers, velocity_estimate, ParallelLoop{});
}

std::int64_t applyViscosityBender2017Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations, Real *target_strain_rates,
    Real *viscosity_factors, Real *viscosity_multipliers,
    Real *velocity_estimate) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   target_strain_rates, viscosity_factors,
                   viscosity_multipliers, velocity_estimate,
                   DifferentiableLoop{});
}

} // namespace hagelslag
