#include "hagelslag/forces/viscosity/_viscosity_takahashi2015.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_gradient_correction.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

struct ParallelLoop {
  static constexpr bool parallel = true;
  template <class Function> void particles(std::int64_t count, Function fn) {
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < count; ++particle)
      fn(particle, omp_get_thread_num());
  }
};

struct DifferentiableLoop {
  static constexpr bool parallel = false;
  template <class Function> void particles(std::int64_t count, Function fn) {
    for (std::int64_t particle = 0; particle < count; ++particle)
      fn(particle, 0);
  }
};

// gradPhi_j(x_i) (Eq. 31), the corrected replacement for gradW_ij. `centre` is
// the particle the shape function is evaluated *at*, whose matrix J_centre is
// used, and `disp` is x_centre - x_other. Falls back to the plain kernel
// gradient when the correction is off, so the uncorrected model is bit for bit
// the SPlisHSPlasH one.
inline void viscosityGradient(const FluidModelView &fluid, std::int64_t centre,
                              const Real *disp, Real *out) {
  if (!fluid.gradient_correction_enabled ||
      fluid.gradient_correction_matrices == nullptr) {
    SimulationKernel::gradW(disp, fluid.support_radius, out, fluid.sim2d,
                            fluid.kernel_method);
    return;
  }
  const Real distance =
      std::sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]);
  const Real kernel_value = SimulationKernel::W(
      distance, fluid.support_radius, fluid.sim2d, fluid.kernel_method);
  correctedShapeGradient(
      correctionMatrix(fluid.gradient_correction_matrices, centre,
                       kCorrectionSph),
      disp, kernel_value, out);
}

// Pass 1, Eq. 37 uncorrected / Eq. 39 corrected:
//   grad v_i = sum_j (m_j/rho_j) (v_j - v_i) gradPhi_j(x_i)^T
// then E_i = rho0 * nu * (grad v + grad v^T), the viscous stress 2 mu E.
//
// Pass 2, Eq. 36 uncorrected / Eq. 38 corrected:
//   a_i = sum_j m_j ( E_i/rho_i^2 gradPhi_j(x_i) - E_j/rho_j^2 gradPhi_i(x_j) )
// Uncorrected, gradPhi_i(x_j) = gradW_ji = -gradW_ij, so the second term's
// sign flips and this is exactly SPlisHSPlasH's
// m_j (E_i/rho_i^2 + E_j/rho_j^2) gradW_ij. Corrected the two gradients are
// independent (J_i != J_j) and both must appear, which is what keeps the
// pairwise accelerations equal and opposite -- the paper's symmetric formula
// (Eq. 16) and the reason this model conserves linear and angular momentum.
template <class Loop>
void computeViscousAcceleration(const FluidModelView &fluid,
                                const SimulationParameters &parameters,
                                const Real *velocities, Real *viscous_stress,
                                Real *acceleration, Loop loop) {
  const std::int64_t count = fluid.active_count;
  const Real stress_scale = fluid.density0 * parameters.viscosity;

  loop.particles(count, [&](std::int64_t i, int) {
    Real gradient_velocity[9] = {};
    const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      Real displacement[3], gradient[3];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      viscosityGradient(fluid, i, displacement, gradient);
      const Real volume = fluid.density0 * fluid.volumes[j] /
                          fluid.densities[j];
      const Real difference[3] = {velocities[3 * j + 0] - velocities[3 * i + 0],
                                  velocities[3 * j + 1] - velocities[3 * i + 1],
                                  velocities[3 * j + 2] - velocities[3 * i + 2]};
      for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
          gradient_velocity[3 * row + column] +=
              volume * difference[row] * gradient[column];
    }
    Real *stress = viscous_stress + 9 * i;
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column)
        stress[3 * row + column] =
            stress_scale * (gradient_velocity[3 * row + column] +
                            gradient_velocity[3 * column + row]);
  });

  loop.particles(count, [&](std::int64_t i, int) {
    Real result[3] = {};
    const Real density_i = fluid.densities[i];
    const Real inverse_density_i2 = Real{1} / (density_i * density_i);
    const Real *stress_i = viscous_stress + 9 * i;
    const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      Real displacement[3], gradient_own[3];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      viscosityGradient(fluid, i, displacement, gradient_own);
      const Real reversed[3] = {-displacement[0], -displacement[1],
                                -displacement[2]};
      Real gradient_at_neighbor[3];
      viscosityGradient(fluid, j, reversed, gradient_at_neighbor);

      const Real density_j = fluid.densities[j];
      const Real inverse_density_j2 = Real{1} / (density_j * density_j);
      const Real mass_j = fluid.density0 * fluid.volumes[j];
      const Real *stress_j = viscous_stress + 9 * j;
      for (int row = 0; row < 3; ++row) {
        Real own = Real{0};
        Real neighbor = Real{0};
        for (int column = 0; column < 3; ++column) {
          own += stress_i[3 * row + column] * gradient_own[column];
          neighbor += stress_j[3 * row + column] * gradient_at_neighbor[column];
        }
        result[row] +=
            mass_j * (own * inverse_density_i2 - neighbor * inverse_density_j2);
      }
    }
    acceleration[3 * i + 0] = result[0];
    acceleration[3 * i + 1] = result[1];
    acceleration[3 * i + 2] = result[2];
  });
}

// (I - dt A) v, the matrix-free product the CG drives.
template <class Loop>
void matrixVectorProduct(const FluidModelView &fluid,
                         const SimulationParameters &parameters, Real dt,
                         const Real *input, Real *output, Real *viscous_stress,
                         Real *acceleration, Loop loop) {
  computeViscousAcceleration(fluid, parameters, input, viscous_stress,
                             acceleration, loop);
  loop.particles(fluid.active_count, [&](std::int64_t i, int) {
    for (int component = 0; component < 3; ++component)
      output[3 * i + component] =
          input[3 * i + component] - dt * acceleration[3 * i + component];
  });
}

template <class Loop>
Real dotProduct(const Real *first, const Real *second, std::int64_t count,
                Loop) {
  Real sum = Real{0};
  if constexpr (Loop::parallel) {
#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (std::int64_t index = 0; index < count; ++index)
      sum += first[index] * second[index];
  } else {
    for (std::int64_t index = 0; index < count; ++index)
      sum += first[index] * second[index];
  }
  return sum;
}

template <class Loop>
std::int64_t applyWith(const FluidModelView &fluid,
                       const SimulationParameters &parameters, Real dt,
                       Real *accelerations,
                       const ViscosityTakahashi2015Workspace &workspace,
                       Loop loop) {
  const std::int64_t count = fluid.active_count;
  const std::int64_t size = 3 * count;
  if (count == 0)
    return 0;

  Real *rhs = workspace.right_hand_side;
  Real *solution = workspace.solution;
  Real *residual = workspace.residual;
  Real *direction = workspace.search_direction;
  Real *matrix_direction = workspace.matrix_search_direction;

  // b = v*, and x starts at zero exactly as SPlisHSPlasH does, so the first
  // residual is b itself.
  loop.particles(count, [&](std::int64_t i, int) {
    for (int component = 0; component < 3; ++component) {
      rhs[3 * i + component] = fluid.velocities[3 * i + component];
      solution[3 * i + component] = Real{0};
      residual[3 * i + component] = fluid.velocities[3 * i + component];
      direction[3 * i + component] = fluid.velocities[3 * i + component];
    }
  });

  // Unpreconditioned CG, matching Eigen's
  // ConjugateGradient<..., IdentityPreconditioner> and its relative stopping
  // criterion ||r|| <= tolerance * ||b||.
  Real residual_squared = dotProduct(residual, residual, size, loop);
  const Real threshold =
      parameters.maximum_viscosity_error * parameters.maximum_viscosity_error *
      dotProduct(rhs, rhs, size, loop);
  std::int64_t iteration = 0;
  while (iteration < parameters.maximum_viscosity_iterations &&
         residual_squared > threshold) {
    matrixVectorProduct(fluid, parameters, dt, direction, matrix_direction,
                        workspace.viscous_stress, workspace.acceleration, loop);
    const Real denominator = dotProduct(direction, matrix_direction, size, loop);
    if (!(std::fabs(denominator) > Real{0}))
      break;
    const Real alpha = residual_squared / denominator;
    loop.particles(count, [&](std::int64_t i, int) {
      for (int component = 0; component < 3; ++component) {
        solution[3 * i + component] += alpha * direction[3 * i + component];
        residual[3 * i + component] -=
            alpha * matrix_direction[3 * i + component];
      }
    });
    const Real next_residual_squared =
        dotProduct(residual, residual, size, loop);
    const Real beta = next_residual_squared / residual_squared;
    loop.particles(count, [&](std::int64_t i, int) {
      for (int component = 0; component < 3; ++component)
        direction[3 * i + component] =
            residual[3 * i + component] + beta * direction[3 * i + component];
    });
    residual_squared = next_residual_squared;
    ++iteration;
  }

  loop.particles(count, [&](std::int64_t i, int) {
    for (int component = 0; component < 3; ++component)
      accelerations[3 * i + component] +=
          (solution[3 * i + component] - fluid.velocities[3 * i + component]) /
          dt;
  });

  // Boundary XSPH friction, exactly as Viscosity_Takahashi2015::step(). Note
  // the reference does not scale this term by the viscosity coefficient.
  const Real inverse_dt = Real{1} / dt;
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
      const Real coefficient = -inverse_dt * Real{0.1} *
                               (fluid.density0 * fluid.boundary_volumes[slot] /
                                fluid.densities[i]) *
                               kernel;
      Real boundary_acceleration[3];
      for (int component = 0; component < 3; ++component) {
        const Real wall = fluid.boundary_velocities == nullptr
                              ? Real{0}
                              : fluid.boundary_velocities[3 * slot + component];
        boundary_acceleration[component] =
            coefficient * (fluid.velocities[3 * i + component] - wall);
        accelerations[3 * i + component] += boundary_acceleration[component];
      }
      if (fluid.body_force != nullptr && fluid.body_dynamic != nullptr &&
          fluid.body_dynamic[body]) {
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

void ViscosityTakahashi2015State::resize(std::int64_t particle_count) {
  particle_count_ = particle_count;
  viscous_stress_.resize(9 * particle_count);
  acceleration_.resize(3 * particle_count);
  right_hand_side_.resize(3 * particle_count);
  solution_.resize(3 * particle_count);
  residual_.resize(3 * particle_count);
  search_direction_.resize(3 * particle_count);
  matrix_search_direction_.resize(3 * particle_count);
}

std::int64_t applyViscosityTakahashi2015(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityTakahashi2015Workspace &workspace) {
  return applyWith(fluid, parameters, time_step_size, accelerations, workspace,
                   ParallelLoop{});
}

std::int64_t applyViscosityTakahashi2015Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityTakahashi2015Workspace &workspace) {
  return applyWith(fluid, parameters, time_step_size, accelerations, workspace,
                   DifferentiableLoop{});
}

} // namespace hagelslag
