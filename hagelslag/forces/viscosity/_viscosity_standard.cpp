#include "hagelslag/forces/viscosity/_viscosity_standard.h"

#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_gradient_correction.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

// Averaged correction matrix for a fluid pair, 0.5*(J_i + J_j).
//
// The plain kernel gradient is exactly antisymmetric, gradW_ij = -gradW_ji,
// and that is what makes the pairwise viscous accelerations equal and
// opposite. A one-sided corrected gradient -J_i x_ij W is not: swapping i and
// j gives -J_j x_ji W, which is not its negative because J_i != J_j. Using it
// here cost this model an order of magnitude in momentum conservation
// (measured: linear error 4.9e-4 -> 4.2e-3 per step).
//
// Averaging the two matrices restores the property exactly -- with
// M = 0.5*(J_i + J_j), g_ij = -M x_ij W flips sign under the swap since M is
// symmetric in i,j and x_ij is antisymmetric -- so conservation returns to the
// uncorrected model's own level while the gradient stays linear consistent to
// the accuracy of the averaged matrix.
//
// Takahashi2015 does not need this: its Eq. 38 already carries both
// gradPhi_j(x_i) and gradPhi_i(x_j) explicitly, which is the paper's symmetric
// formula (Eq. 16). This model has only one gradient per pair, so the
// symmetry has to live in the matrix instead.
inline void averagedCorrectionMatrix(const FluidModelView &fluid,
                                     std::int64_t i, std::int64_t j,
                                     Real *out) {
  const Real *a = correctionMatrix(fluid.gradient_correction_matrices, i,
                                   kCorrectionRest);
  const Real *b = correctionMatrix(fluid.gradient_correction_matrices, j,
                                   kCorrectionRest);
  for (int entry = 0; entry < 9; ++entry)
    out[entry] = Real{0.5} * (a[entry] + b[entry]);
}

// Boundary samples carry no correction matrix of their own, so the fluid
// particle's own J_i is all there is -- the one-sided form of Eq. 34.
inline void standardViscosityGradient(const FluidModelView &fluid,
                                      std::int64_t i, const Real *disp,
                                      Real *out) {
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
      correctionMatrix(fluid.gradient_correction_matrices, i, kCorrectionRest),
      disp, kernel_value, out);
}

struct ParallelParticleLoop {
  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      operation(particle, omp_get_thread_num());
    }
  }
};

struct DifferentiableParticleLoop {
  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle) {
      operation(particle, 0);
    }
  }
};

// Two orthonormal tangent vectors spanning the plane normal to `n` (unit).
// Mirrors SPlisHSPlasH MathFunctions::getOrthogonalVectors.
inline void orthogonalVectors(const Real *n, Real *x, Real *y) {
  Real v[3] = {Real{1}, Real{0}, Real{0}};
  if (std::fabs(v[0] * n[0] + v[1] * n[1] + v[2] * n[2]) > Real{0.999}) {
    v[0] = Real{0};
    v[1] = Real{1};
    v[2] = Real{0};
  }
  // x = n x v
  x[0] = n[1] * v[2] - n[2] * v[1];
  x[1] = n[2] * v[0] - n[0] * v[2];
  x[2] = n[0] * v[1] - n[1] * v[0];
  // y = n x x
  y[0] = n[1] * x[2] - n[2] * x[1];
  y[1] = n[2] * x[0] - n[0] * x[2];
  y[2] = n[0] * x[1] - n[1] * x[0];
  const Real xl = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
  const Real yl = std::sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
  const Real xi = xl > Real{0} ? Real{1} / xl : Real{0};
  const Real yi = yl > Real{0} ? Real{1} / yl : Real{0};
  x[0] *= xi;
  x[1] *= xi;
  x[2] *= xi;
  y[0] *= yi;
  y[1] *= yi;
  y[2] *= yi;
}

// Shepard interpolation of the fluid velocity at a point, over the fluid
// neighbours of `particle` and the particle itself. Mirroring this about the
// wall (Adami, Hu & Adams 2012) is what makes no-slip a boundary condition
// rather than a friction force with a tunable strength.
inline void shepardFluidVelocity(const FluidModelView &fluid,
                                 std::int64_t particle, const Real *point,
                                 Real *result) {
  Real weight_sum = Real{0};
  Real weighted[3] = {Real{0}, Real{0}, Real{0}};
  const auto accumulate = [&](std::int64_t j) {
    const Real dx[3] = {point[0] - fluid.positions[3 * j + 0],
                        point[1] - fluid.positions[3 * j + 1],
                        point[2] - fluid.positions[3 * j + 2]};
    const Real distance =
        std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
    const Real weight = SimulationKernel::W(distance, fluid.support_radius,
                                            fluid.sim2d, fluid.kernel_method);
    if (weight <= Real{0})
      return;
    weight_sum += weight;
    for (int c = 0; c < 3; ++c)
      weighted[c] += weight * fluid.velocities[3 * j + c];
  };
  accumulate(particle);
  const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[particle];
  const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[particle + 1];
  for (std::int64_t edge = begin; edge < end; ++edge)
    accumulate(static_cast<std::int64_t>(
        fluid.neighborhood.fluid_neighbor_indices[edge]));
  if (!(weight_sum > Real{0})) {
    for (int c = 0; c < 3; ++c)
      result[c] = fluid.velocities[3 * particle + c];
    return;
  }
  const Real inverse = Real{1} / weight_sum;
  for (int c = 0; c < 3; ++c)
    result[c] = weighted[c] * inverse;
}

// Standard viscosity from Ihmsen et al. [IOS+14], using the same stabilized
// kernel-Laplacian approximation as SPlisHSPlasH Viscosity_Standard.
template <typename ParticleLoop>
void applyStandardViscosityWith(const FluidModelView &fluid,
                                const SimulationParameters &parameters,
                                Real *accel,
                                const ParticleLoop &for_particles) {
  const Real h2 = fluid.support_radius * fluid.support_radius;
  const Real dimension_factor = fluid.sim2d ? Real{8} : Real{10};
  for_particles.gather(fluid, [&](int64_t i, int thread) {
    if (!fluid.active[i])
      return;
    Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
    const int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const int64_t row_count =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1] - row_begin;
    const Real *vg_row =
        fluid.neighborhood.fluid_volume_gradient + 3 * row_begin;
    const unsigned int *ids =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
    const bool corrected = fluid.gradient_correction_enabled &&
                           fluid.gradient_correction_matrices != nullptr;
    for (int64_t k = 0; k < row_count; ++k) {
      const int64_t j = static_cast<int64_t>(ids[k]);
      Real dx[3];
      displacement(fluid.positions, i, j, dx);
      Real corrected_vg[3];
      const Real *vg;
      if (corrected) {
        const Real distance = std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] +
                                        dx[2] * dx[2]);
        const Real kernel_value = SimulationKernel::W(
            distance, fluid.support_radius, fluid.sim2d, fluid.kernel_method);
        Real averaged[9];
        averagedCorrectionMatrix(fluid, i, j, averaged);
        correctedVolumeGradientAtI(averaged, dx, kernel_value,
                                   fluid.volumes[j], corrected_vg);
        vg = corrected_vg;
      } else {
        vg = vg_row + 3 * k;
      }
      const Real dist2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
      const Real vel_diff[3] = {
          fluid.velocities[3 * i + 0] - fluid.velocities[3 * j + 0],
          fluid.velocities[3 * i + 1] - fluid.velocities[3 * j + 1],
          fluid.velocities[3 * i + 2] - fluid.velocities[3 * j + 2],
      };
      const Real projected =
          vel_diff[0] * dx[0] + vel_diff[1] * dx[1] + vel_diff[2] * dx[2];
      const Real coeff = (dimension_factor * parameters.viscosity *
                          fluid.density0 * projected) /
                         (fluid.densities[j] * (dist2 + Real{0.01} * h2));
      ax += coeff * vg[0];
      ay += coeff * vg[1];
      az += coeff * vg[2];
    }
    // Wall coupling. When the boundary model supplies mirrored wall
    // velocities the wall is the Adami, Hu & Adams (2012) no-slip wall: its
    // samples couple with the *fluid* viscosity, exactly as fluid neighbours
    // do, and the mirror v_b = 2 v_wall - vtilde_b supplies the wall shear.
    // That is parameter-free and is what actually holds no-slip.
    //
    // A volume map has no samples to mirror, so it keeps SPlisHSPlasH's
    // behaviour: coupling only through the explicit boundary-viscosity
    // coefficient, which is zero (free-slip) unless the scene sets it.
    const bool no_slip_wall = fluid.boundary_no_slip;
    const Real wall_viscosity =
        no_slip_wall ? parameters.viscosity : parameters.boundary_viscosity;
    if (wall_viscosity != Real{0}) {
      const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
      for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
           ++boundary_index) {
        std::int64_t j;
        std::int64_t body;
        if (!boundaryNeighbor(fluid, i, boundary_index, j, body))
          continue;
        if (hasParticleSampleBoundary(fluid)) {
          Real displacement[3];
          Real gradient[3];
          boundaryDisplacement(fluid, i, j, displacement);
          standardViscosityGradient(fluid, i, displacement, gradient);
          const Real *boundary_velocity =
              ((no_slip_wall && fluid.boundary_noslip_velocities != nullptr)
                   ? fluid.boundary_noslip_velocities
                   : fluid.boundary_velocities) +
              3 * j;
          const Real velocity_difference[3] = {
              fluid.velocities[3 * i] - boundary_velocity[0],
              fluid.velocities[3 * i + 1] - boundary_velocity[1],
              fluid.velocities[3 * i + 2] - boundary_velocity[2]};
          const Real distance_squared = displacement[0] * displacement[0] +
                                        displacement[1] * displacement[1] +
                                        displacement[2] * displacement[2];
          const Real projected_velocity =
              velocity_difference[0] * displacement[0] +
              velocity_difference[1] * displacement[1] +
              velocity_difference[2] * displacement[2];
          const Real coefficient =
              dimension_factor * wall_viscosity *
              (fluid.density0 * fluid.boundary_volumes[j] /
               fluid.densities[i]) *
              projected_velocity / (distance_squared + Real{0.01} * h2);
          ax += coefficient * gradient[0];
          ay += coefficient * gradient[1];
          az += coefficient * gradient[2];
          if (fluid.body_force != nullptr && fluid.body_torque != nullptr &&
              fluid.body_position != nullptr && fluid.body_dynamic[body]) {
            const Real mass = fluid.density0 * fluid.volumes[i];
            const Real force[3] = {-mass * coefficient * gradient[0],
                                   -mass * coefficient * gradient[1],
                                   -mass * coefficient * gradient[2]};
            const Real *point = fluid.boundary_positions + 3 * j;
            const Real *center = fluid.body_position + 3 * body;
            const Real arm[3] = {point[0] - center[0], point[1] - center[1],
                                 point[2] - center[2]};
            const int64_t base = fluid.bodyForceBase(body, thread);
            for (int component = 0; component < 3; ++component)
              fluid.body_force[base + component] += force[component];
            fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
            fluid.body_torque[base + 1] +=
                arm[2] * force[0] - arm[0] * force[2];
            fluid.body_torque[base + 2] +=
                arm[0] * force[1] - arm[1] * force[0];
          }
          continue;
        }
        // No-slip via tangential spreading (SPlisHSPlasH Viscosity_Standard,
        // volume-map branch): the boundary volume Vj is split into 4 virtual
        // samples placed in the tangent plane at the contact xj, so the viscous
        // force resists sliding (tangential) motion, not just normal approach.
        const Real xi[3] = {fluid.positions[3 * i + 0],
                            fluid.positions[3 * i + 1],
                            fluid.positions[3 * i + 2]};
        const Real xj[3] = {
            fluid.boundary_positions[3 * j + 0],
            fluid.boundary_positions[3 * j + 1],
            fluid.boundary_positions[3 * j + 2],
        };
        Real normal[3] = {xj[0] - xi[0], xj[1] - xi[1],
                          xj[2] - xi[2]}; // -(xi-xj)
        const Real nl =
            std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                      normal[2] * normal[2]);
        if (nl <= Real{0.0001})
          continue;
        normal[0] /= nl;
        normal[1] /= nl;
        normal[2] /= nl;
        Real t1[3], t2[3];
        orthogonalVectors(normal, t1, t2);
        const Real dist =
            (Real{1.0} - nl / fluid.support_radius) * fluid.support_radius;
        const Real bv_xj[3] = {
            fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 0]
                                      : Real{0},
            fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 1]
                                      : Real{0},
            fluid.boundary_velocities ? fluid.boundary_velocities[3 * j + 2]
                                      : Real{0},
        };
        const Real vol =
            Real{0.25} * fluid.boundary_volumes[j]; // quarter volume per sample
        const Real signs[4] = {-1, 1, -1, 1};
        const Real *tangent[4] = {t1, t1, t2, t2};
        for (int s = 0; s < 4; ++s) {
          const Real *t = tangent[s];
          const Real sgn = signs[s];
          // sample xk = xj +/- t*dist; xixk = xi - xk.
          const Real xk[3] = {xj[0] + sgn * dist * t[0],
                              xj[1] + sgn * dist * t[1],
                              xj[2] + sgn * dist * t[2]};
          const Real xixk[3] = {xi[0] - xk[0], xi[1] - xk[1], xi[2] - xk[2]};
          Real bv[3] = {bv_xj[0], bv_xj[1], bv_xj[2]};
          if (fluid.body_angular_velocity != nullptr) {
            const Real offset[3] = {xk[0] - xj[0], xk[1] - xj[1],
                                    xk[2] - xj[2]};
            const Real *omega = fluid.body_angular_velocity + 3 * body;
            const Real angular_velocity[3] = {
                omega[1] * offset[2] - omega[2] * offset[1],
                omega[2] * offset[0] - omega[0] * offset[2],
                omega[0] * offset[1] - omega[1] * offset[0]};
            for (int c = 0; c < 3; ++c)
              bv[c] += angular_velocity[c];
          }
          if (no_slip_wall) {
            // Adami et al. (2012): mirror the interpolated fluid velocity
            // about the wall so the surface value is the wall's by
            // construction. Without this the coupling is Navier slip, which
            // only reaches no-slip as the coefficient grows without bound.
            Real interpolated[3];
            shepardFluidVelocity(fluid, i, xk, interpolated);
            for (int c = 0; c < 3; ++c)
              bv[c] = Real{2} * bv[c] - interpolated[c];
          }
          Real grad[3];
          SimulationKernel::gradW(xixk, fluid.support_radius, grad, fluid.sim2d,
                                  fluid.kernel_method);
          const Real r2 =
              xixk[0] * xixk[0] + xixk[1] * xixk[1] + xixk[2] * xixk[2];
          const Real projected =
              (fluid.velocities[3 * i + 0] - bv[0]) * xixk[0] +
              (fluid.velocities[3 * i + 1] - bv[1]) * xixk[1] +
              (fluid.velocities[3 * i + 2] - bv[2]) * xixk[2];
          const Real coeff =
              (dimension_factor * wall_viscosity * vol * projected) /
                             (r2 + Real{0.01} * h2);
          const Real sample_accel[3] = {coeff * grad[0], coeff * grad[1],
                                        coeff * grad[2]};
          ax += sample_accel[0];
          ay += sample_accel[1];
          az += sample_accel[2];
          if (fluid.body_force != nullptr && fluid.body_torque != nullptr &&
              fluid.body_position != nullptr && fluid.body_dynamic[body]) {
            const Real mass = fluid.density0 * fluid.volumes[i];
            const Real force[3] = {-mass * sample_accel[0],
                                   -mass * sample_accel[1],
                                   -mass * sample_accel[2]};
            const Real *center = fluid.body_position + 3 * body;
            const Real arm[3] = {xk[0] - center[0], xk[1] - center[1],
                                 xk[2] - center[2]};
            const int64_t base = fluid.bodyForceBase(body, thread);
            for (int c = 0; c < 3; ++c)
              fluid.body_force[base + c] += force[c];
            fluid.body_torque[base + 0] +=
                arm[1] * force[2] - arm[2] * force[1];
            fluid.body_torque[base + 1] +=
                arm[2] * force[0] - arm[0] * force[2];
            fluid.body_torque[base + 2] +=
                arm[0] * force[1] - arm[1] * force[0];
          }
        }
      }
    }
    accel[3 * i + 0] += ax;
    accel[3 * i + 1] += ay;
    accel[3 * i + 2] += az;
  });
}

} // namespace

void applyViscosityStandard(const FluidModelView &fluid,
                            const SimulationParameters &parameters,
                            Real *acceleration) {
  applyStandardViscosityWith(fluid, parameters, acceleration,
                             ParallelParticleLoop{});
}

void applyViscosityStandardReplay(const FluidModelView &fluid,
                                  const SimulationParameters &parameters,
                                  Real *acceleration) {
  applyStandardViscosityWith(fluid, parameters, acceleration,
                             DifferentiableParticleLoop{});
}

} // namespace hagelslag
