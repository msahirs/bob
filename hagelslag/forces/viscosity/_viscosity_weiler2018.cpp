#include "hagelslag/forces/viscosity/_viscosity_weiler2018.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"
#include "hagelslag/solvers/sph/_particle_loop.h"

namespace hagelslag {
namespace {

// Weiler's per-particle cost is strongly non-uniform: a wall-adjacent particle
// additionally runs four tangential boundary samples (Bender et al. 2020
// Sec. 4.4), and the sweeps that need a sample velocity evaluate a full Shepard
// interpolation over that particle's fluid neighbours for each one. That is
// several times an interior particle's cost, and because the particles are
// Z-order sorted the expensive ones land in contiguous runs rather than spread
// evenly. An unchunked static schedule hands each thread one such run, so one
// thread inherits most of the wall shell: measured on the 3D dam break at 8
// threads, the slowest thread did 2.03x the mean thread's work and just over
// half the parallel window was spent waiting at the barrier.
//
// Interleaving fixed 256-particle blocks round-robin averages the wall shell
// over all threads while keeping each block contiguous enough to stay
// gather-friendly. It is deterministic, unlike guided/dynamic, which matters
// because the PCG reductions below must not vary run to run. Measured on the
// 3D dam break (50k particles, 8 threads): imbalance 2.03x -> 1.03x, and
// 59.9 -> 48.9 ms/step, with the solver's output bit-identical.
//
// neighborBalancedParticleRange (solvers/sph/_parallel.h) is not used here:
// its cost model is linear in a particle's edge count, which is exactly the
// term that does *not* capture this model's boundary-sample cost.
constexpr std::int64_t kViscosityChunk = 256;

// The two loop policies every stage in this file is instantiated with: the
// parallel one for the forward solve, the serial one for the differentiable
// replay. Both now come from solvers/sph/_particle_loop.h so that all models
// share one definition instead of each carrying a private copy.
using ParallelLoop = ParallelParticleLoop;
using DifferentiableLoop = DifferentiableParticleLoop;

inline void orthogonalVectors(const Real *normal, Real *first, Real *second) {
  Real axis[3] = {Real{1}, Real{0}, Real{0}};
  if (std::fabs(normal[0]) > Real{0.999}) {
    axis[0] = Real{0};
    axis[1] = Real{1};
  }
  first[0] = normal[1] * axis[2] - normal[2] * axis[1];
  first[1] = normal[2] * axis[0] - normal[0] * axis[2];
  first[2] = normal[0] * axis[1] - normal[1] * axis[0];
  const Real inverse_length =
      Real{1} / std::sqrt(first[0] * first[0] + first[1] * first[1] +
                          first[2] * first[2]);
  for (int component = 0; component < 3; ++component)
    first[component] *= inverse_length;
  second[0] = normal[1] * first[2] - normal[2] * first[1];
  second[1] = normal[2] * first[0] - normal[0] * first[2];
  second[2] = normal[0] * first[1] - normal[1] * first[0];
}

// The RKPM gradient correction is deliberately NOT applied in this model.
// Weiler's stencil is Laplacian-form and contracts (v_i - v_j) . x_ij, which
// vanishes identically for a rigid rotation -- so the rotating-cube experiment
// that validates the correction in Takahashi2015 (62.3 -> 0) and Bender2017
// (1e39 -> 4e-13) cannot exercise it here at all: there is no ghost force to
// remove. Wiring it up was tried and measured: it changes a non-rigid result
// by ~12% and costs ~2 extra CG iterations, but nothing establishes that the
// change is an improvement. It also cannot cancel exactly, because the stencil
// carries an extra 1/(|x_ij|^2 + 0.01 h^2) weight, so linear exactness would
// need J_i to invert that same weighted matrix, which is neither matrix Eq. 30
// defines. Validating it needs a case with a known analytic answer for a
// Laplacian operator, which the rigid rotation cannot provide.
inline void addDyadicAction(const Real *gradient, const Real *displacement,
                            Real coefficient, const Real *vector,
                            Real *result) {
  const Real projection = vector[0] * displacement[0] +
                          vector[1] * displacement[1] +
                          vector[2] * displacement[2];
  for (int component = 0; component < 3; ++component)
    result[component] += coefficient * projection * gradient[component];
}

inline void addDyadicMatrix(const Real *gradient, const Real *displacement,
                            Real coefficient, Real *matrix) {
  for (int row = 0; row < 3; ++row)
    for (int column = 0; column < 3; ++column)
      matrix[3 * row + column] +=
          coefficient * gradient[row] * displacement[column];
}

inline Real boundaryViscosityCoefficient(const FluidModelView &fluid,
                                         Real dynamic_viscosity, Real volume,
                                         Real density) {
  const Real volume_term = hasVolumeMapBoundary(fluid)
                               ? volume
                               : fluid.density0 * volume / density;
  return (fluid.sim2d ? Real{8} : Real{10}) * dynamic_viscosity * volume_term;
}

inline std::int64_t viscosityBoundarySampleCount(const FluidModelView &fluid,
                                                 std::int64_t particle) {
  const std::int64_t contacts = boundaryNeighborCount(fluid, particle);
  if (!hasVolumeMapBoundary(fluid))
    return contacts;
  // Bender et al. 2020 Sec. 4.4 places four tangential samples, two along each
  // of the two tangents spanning the plane perpendicular to the normal. In two
  // dimensions that plane is a line: one of those tangents is the out-of-plane
  // axis, and samples displaced along it land outside the simulation slab,
  // where they contribute a spurious separation and gradient. Two samples then
  // carry the whole tangential coupling instead of four, halving the wall
  // shear. Use the in-plane tangent only, and give each of its two samples
  // half of V_B rather than a quarter, so the volume the four points were
  // meant to represent is preserved.
  return (fluid.sim2d ? 2 : 4) * contacts;
}

// Dynamic viscosity the wall couples with. When the boundary model supplies
// mirrored wall velocities the wall is the Adami, Hu & Adams (2012) no-slip
// wall: it couples at the fluid viscosity, exactly as a fluid neighbour does,
// and the mirror carries the wall shear -- no free parameter. A volume map has
// no samples to mirror and keeps SPlisHSPlasH's explicit boundary
// coefficient, which is zero (free-slip) unless the scene sets it.
inline bool usesNoSlipWall(const FluidModelView &fluid) {
  return fluid.boundary_no_slip;
}

// A volume map couples tangentially through the boundary viscosity mu_B, using
// the four tangential surface points of Bender et al. 2020 (TVCG),
// "Implicit Frictional Boundary Handling for SPH", Sec. 4.4: the samples sit
// at x* +/- 0.5 r along two tangents, each carries 0.25 V_B, and each takes the
// rigid body's own velocity (their Eq. 17) -- not a mirrored one. mu_B is a
// material coefficient of the fluid-solid pair there, not a derived quantity.
inline Real wallDynamicViscosity(const FluidModelView &fluid,
                                 const SimulationParameters &parameters) {
  if (!usesNoSlipWall(fluid))
    return parameters.boundary_viscosity * fluid.density0;
  return parameters.viscosity * fluid.density0;
}

// Shepard interpolation of the fluid velocity at an arbitrary point, over the
// fluid neighbours of `particle` (and the particle itself). This is the
// vtilde of Adami, Hu & Adams (2012); mirroring it about the wall is what
// turns a friction force into a boundary condition, because it makes the
// interpolated velocity *at the wall surface* equal the wall velocity to
// first order. Falls back to the particle's own velocity where no neighbour
// carries weight, which mirrors to exactly the wall velocity.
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

template <bool ComputeVelocity>
inline bool viscosityBoundarySample(const FluidModelView &fluid,
                                    Real tangential_distance_factor,
                                    std::int64_t particle,
                                    std::int64_t sample_index,
                                    std::int64_t &slot, std::int64_t &body,
                                    Real *sample_displacement, Real &volume,
                                    Real *sample_velocity) {
  const bool aligned = hasVolumeMapBoundary(fluid);
  const int samples_per_contact = fluid.sim2d ? 2 : 4;
  const std::int64_t ordinal =
      aligned ? sample_index / samples_per_contact : sample_index;
  const int tangent_sample =
      aligned ? static_cast<int>(sample_index % samples_per_contact) : 0;
  if (!boundaryNeighbor(fluid, particle, ordinal, slot, body))
    return false;
  boundaryDisplacement(fluid, particle, slot, sample_displacement);
  if (!aligned) {
    volume = fluid.boundary_volumes[slot];
    if constexpr (ComputeVelocity) {
      const Real *wall = usesNoSlipWall(fluid)
                             ? fluid.boundary_noslip_velocities
                             : fluid.boundary_velocities;
      sample_velocity[0] = wall[3 * slot];
      sample_velocity[1] = wall[3 * slot + 1];
      sample_velocity[2] = wall[3 * slot + 2];
    }
    return true;
  }
  Real normal[3] = {-sample_displacement[0], -sample_displacement[1],
                    -sample_displacement[2]};
  const Real normal_length = std::sqrt(
      normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  if (normal_length <= Real{0.0001})
    return false;
  for (Real &component : normal)
    component /= normal_length;
  Real tangent_first[3], tangent_second[3];
  orthogonalVectors(normal, tangent_first, tangent_second);
  const Real distance = tangential_distance_factor * fluid.support_radius;
  // Bender et al. 2020 Eq. 14 and Fig. 5 put the tangential samples around
  // x* = xi - dist*n, the closest point on the surface. boundary_positions
  // holds the contact point instead, which is pushed at least a diameter from
  // the particle to keep the pressure forces tame -- so building the samples
  // there would place them further from the fluid than the method intends and
  // weaken the tangential coupling, which falls off as gradW/|x_ik|^2.
  Real surface_point[3];
  const Real *contact = fluid.boundary_positions + 3 * slot;
  if (fluid.boundary_surface_distance != nullptr) {
    const Real surface_distance = fluid.boundary_surface_distance[slot];
    for (int component = 0; component < 3; ++component) {
      surface_point[component] = fluid.positions[3 * particle + component] -
                                 surface_distance * normal[component];
    }
    contact = surface_point;
  }
  const Real *omega = fluid.body_angular_velocity + 3 * body;
  const Real sign = tangent_sample % 2 == 0 ? Real{-1} : Real{1};
  // orthogonalVectors returns the out-of-plane axis as one of the two tangents
  // in 2-D; keep only the one that lies in the simulation plane.
  const Real *tangent =
      fluid.sim2d
          ? (std::abs(tangent_first[2]) < std::abs(tangent_second[2])
                 ? tangent_first
                 : tangent_second)
          : (tangent_sample < 2 ? tangent_first : tangent_second);
  Real sample_position[3];
  for (int component = 0; component < 3; ++component) {
    sample_position[component] =
        contact[component] + sign * distance * tangent[component];
    sample_displacement[component] =
        fluid.positions[3 * particle + component] - sample_position[component];
  }
  volume = (fluid.sim2d ? Real{0.5} : Real{0.25}) *
           fluid.boundary_volumes[slot];
  if constexpr (!ComputeVelocity)
    return true;
  const Real offset[3] = {
      sample_position[0] - fluid.boundary_positions[3 * slot + 0],
      sample_position[1] - fluid.boundary_positions[3 * slot + 1],
      sample_position[2] - fluid.boundary_positions[3 * slot + 2]};
  // Bender et al. 2020 (TVCG) Sec. 4.4, Eq. 17: the sample takes the rigid
  // body's velocity at its own position.
  const Real wall_velocity[3] = {
      fluid.boundary_velocities[3 * slot] + omega[1] * offset[2] -
          omega[2] * offset[1],
      fluid.boundary_velocities[3 * slot + 1] + omega[2] * offset[0] -
          omega[0] * offset[2],
      fluid.boundary_velocities[3 * slot + 2] + omega[0] * offset[1] -
          omega[1] * offset[0]};
  if (!usesNoSlipWall(fluid)) {
    // Friction model: the wall velocity itself, coupled at mu_B. Approaches
    // no-slip only as mu_B grows without bound, so it is a Navier-slip
    // condition, not a Dirichlet one.
    sample_velocity[0] = wall_velocity[0];
    sample_velocity[1] = wall_velocity[1];
    sample_velocity[2] = wall_velocity[2];
    return true;
  }
  // No-slip: mirror the interpolated fluid velocity about the wall, so the
  // velocity interpolated at the surface is the wall's to first order
  // regardless of the coupling strength. The four-point geometry, the
  // 0.25 V_B split and the 0.5 r offset are unchanged from Sec. 4.4; only the
  // sample velocity differs, and there is no free coefficient left.
  Real interpolated[3];
  shepardFluidVelocity(fluid, particle, sample_position, interpolated);
  for (int component = 0; component < 3; ++component) {
    sample_velocity[component] =
        Real{2} * wall_velocity[component] - interpolated[component];
  }
  return true;
}

template <bool ComputeInputProduct>
Real matrixVectorProductForParticle(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real dt, const Real *input, Real *output, std::int64_t i) {
  const Real h2 = fluid.support_radius * fluid.support_radius;
  const Real dimension_factor = fluid.sim2d ? Real{8} : Real{10};
  const Real fluid_dynamic_viscosity = parameters.viscosity * fluid.density0;
  const Real boundary_dynamic_viscosity =
      wallDynamicViscosity(fluid, parameters);
  Real action[3] = {};
  const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
  const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
  // Density assembly has already stored V_j * grad W_ij for this immutable
  // neighbour edge. The Weiler operator contains the same product, so use the
  // cache instead of evaluating grad W again in each PCG SpMV. Where the
  // scalar cache is available it is preferred: grad W is parallel to dx, so
  // V_j * grad W is one double rather than three, and this loop already has dx
  // in registers. See NeighborhoodData::fluid_volume_gradient_scale.
  const Real *scale_all = fluid.neighborhood.fluid_volume_gradient_scale;
  if (scale_all != nullptr) {
#pragma omp simd reduction(+ : action[:3])
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      Real displacement[3];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      const Real denominator = displacement[0] * displacement[0] +
                               displacement[1] * displacement[1] +
                               displacement[2] * displacement[2] +
                               Real{0.01} * h2;
      const Real coefficient = dimension_factor * fluid_dynamic_viscosity *
                               fluid.density0 /
                               (fluid.densities[j] * denominator);
      const Real difference[3] = {input[3 * i] - input[3 * j],
                                  input[3 * i + 1] - input[3 * j + 1],
                                  input[3 * i + 2] - input[3 * j + 2]};
      const Real projection = difference[0] * displacement[0] +
                              difference[1] * displacement[1] +
                              difference[2] * displacement[2];
      const Real weight = coefficient * projection * scale_all[edge];
      action[0] += weight * displacement[0];
      action[1] += weight * displacement[1];
      action[2] += weight * displacement[2];
    }
  } else {
#pragma omp simd reduction(+ : action[:3])
    for (std::int64_t edge = begin; edge < end; ++edge) {
      const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
      Real displacement[3];
      hagelslag::displacement(fluid.positions, i, j, displacement);
      const Real *volume_gradient =
          fluid.neighborhood.fluid_volume_gradient + 3 * edge;
      const Real denominator = displacement[0] * displacement[0] +
                               displacement[1] * displacement[1] +
                               displacement[2] * displacement[2] +
                               Real{0.01} * h2;
      const Real coefficient = dimension_factor * fluid_dynamic_viscosity *
                               fluid.density0 /
                               (fluid.densities[j] * denominator);
      const Real difference[3] = {input[3 * i] - input[3 * j],
                                  input[3 * i + 1] - input[3 * j + 1],
                                  input[3 * i + 2] - input[3 * j + 2]};
      addDyadicAction(volume_gradient, displacement, coefficient, difference,
                      action);
    }
  }
  if (boundary_dynamic_viscosity != Real{0}) {
    const std::int64_t sample_count = viscosityBoundarySampleCount(fluid, i);
    for (std::int64_t sample = 0; sample < sample_count; ++sample) {
      std::int64_t slot, body;
      Real dx[3], volume, boundary_velocity[3], gradient[3];
      if (!viscosityBoundarySample<false>(
              fluid, parameters.weiler_tangential_distance_factor, i, sample,
              slot, body, dx, volume, boundary_velocity))
        continue;
      SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                              fluid.kernel_method);
      const Real denominator =
          dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + Real{0.01} * h2;
      const Real coefficient =
          boundaryViscosityCoefficient(fluid, boundary_dynamic_viscosity, volume,
                                       fluid.densities[i]) /
          denominator;
      addDyadicAction(gradient, dx, coefficient, input + 3 * i, action);
    }
  }
  Real input_product = Real{0};
  for (int component = 0; component < 3; ++component) {
    const Real value =
        input[3 * i + component] - dt / fluid.densities[i] * action[component];
    output[3 * i + component] = value;
    if constexpr (ComputeInputProduct)
      input_product += input[3 * i + component] * value;
  }
  return input_product;
}

template <class Loop>
void matrixVectorProduct(const FluidModelView &fluid,
                         const SimulationParameters &parameters, Real dt,
                         const Real *input, Real *output, Loop loop) {
  loop.particles(fluid.active_count, [&](std::int64_t i, int) {
    matrixVectorProductForParticle<false>(fluid, parameters, dt, input, output,
                                          i);
  });
}

// PCG needs p^T A p immediately after this sparse matrix-vector product. Keep
// the reduction in the SpMV traversal: output is already produced a particle at
// a time, so this removes the otherwise separate 3N-vector streaming pass and
// its OpenMP team/reduction without changing the PCG recurrence.
template <class Loop>
Real matrixVectorProductAndInputProduct(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real dt, const Real *input, Real *output, Loop) {
  Real product = Real{0};
  if constexpr (Loop::parallel) {
#pragma omp parallel for reduction(+ : product) schedule(static, kViscosityChunk)
    for (std::int64_t i = 0; i < fluid.active_count; ++i)
      product +=
          matrixVectorProductForParticle<true>(fluid, parameters, dt, input,
                                               output, i);
  } else {
    for (std::int64_t i = 0; i < fluid.active_count; ++i)
      product +=
          matrixVectorProductForParticle<true>(fluid, parameters, dt, input,
                                               output, i);
  }
  return product;
}

template <class Loop>
void computeInverseDiagonal(const FluidModelView &fluid,
                            const SimulationParameters &parameters, Real dt,
                            Real *inverse_blocks, Loop loop) {
  const Real h2 = fluid.support_radius * fluid.support_radius;
  const Real dimension_factor = fluid.sim2d ? Real{8} : Real{10};
  const Real fluid_dynamic_viscosity = parameters.viscosity * fluid.density0;
  const Real boundary_dynamic_viscosity =
      wallDynamicViscosity(fluid, parameters);
  loop.particles(fluid.active_count, [&](std::int64_t i, int) {
    Real block[9] = {};
    const std::int64_t begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid.neighborhood.fluid_neighbor_offsets[i + 1];
    // Match the SpMV above: its fluid-edge gradient is immutable over the PCG
    // solve and was materialized by density assembly as V_j * grad W, in the
    // scalar form where one is available.
    const Real *scale_all = fluid.neighborhood.fluid_volume_gradient_scale;
    if (scale_all != nullptr) {
#pragma omp simd reduction(+ : block[:9])
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        Real displacement[3];
        hagelslag::displacement(fluid.positions, i, j, displacement);
        const Real denominator = displacement[0] * displacement[0] +
                                 displacement[1] * displacement[1] +
                                 displacement[2] * displacement[2] +
                                 Real{0.01} * h2;
        const Real coefficient = dimension_factor * fluid_dynamic_viscosity *
                                 fluid.density0 /
                                 (fluid.densities[j] * denominator);
        const Real weight = coefficient * scale_all[edge];
        for (int row = 0; row < 3; ++row)
          for (int column = 0; column < 3; ++column)
            block[3 * row + column] +=
                weight * displacement[row] * displacement[column];
      }
    } else {
#pragma omp simd reduction(+ : block[:9])
      for (std::int64_t edge = begin; edge < end; ++edge) {
        const std::int64_t j = fluid.neighborhood.fluid_neighbor_indices[edge];
        Real displacement[3];
        hagelslag::displacement(fluid.positions, i, j, displacement);
        const Real *volume_gradient =
            fluid.neighborhood.fluid_volume_gradient + 3 * edge;
        const Real denominator = displacement[0] * displacement[0] +
                                 displacement[1] * displacement[1] +
                                 displacement[2] * displacement[2] +
                                 Real{0.01} * h2;
        const Real coefficient = dimension_factor * fluid_dynamic_viscosity *
                                 fluid.density0 /
                                 (fluid.densities[j] * denominator);
        addDyadicMatrix(volume_gradient, displacement, coefficient, block);
      }
    }
    if (boundary_dynamic_viscosity != Real{0}) {
      const std::int64_t sample_count = viscosityBoundarySampleCount(fluid, i);
      for (std::int64_t sample = 0; sample < sample_count; ++sample) {
        std::int64_t slot, body;
        Real dx[3], volume, boundary_velocity[3], gradient[3];
        if (!viscosityBoundarySample<false>(
                fluid, parameters.weiler_tangential_distance_factor, i, sample,
                slot, body, dx, volume, boundary_velocity))
          continue;
        SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                                fluid.kernel_method);
        const Real denominator =
            dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + Real{0.01} * h2;
        const Real coefficient =
            boundaryViscosityCoefficient(fluid, boundary_dynamic_viscosity,
                                         volume, fluid.densities[i]) /
            denominator;
        addDyadicMatrix(gradient, dx, coefficient, block);
      }
    }
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column)
        block[3 * row + column] *= -dt / fluid.densities[i];
      block[3 * row + row] += Real{1};
    }
    Real *inverse = inverse_blocks + 9 * i;
    invert3x3(block, inverse);
  });
}

template <class Loop>
void computeRightHandSide(const FluidModelView &fluid,
                          const SimulationParameters &parameters, Real dt,
                          const Real *velocity_difference, Real *rhs,
                          Real *guess, Loop loop) {
  const Real h2 = fluid.support_radius * fluid.support_radius;
  const Real boundary_dynamic_viscosity =
      wallDynamicViscosity(fluid, parameters);
  loop.particles(fluid.active_count, [&](std::int64_t i, int) {
    Real boundary_action[3] = {};
    if (boundary_dynamic_viscosity != Real{0}) {
      const std::int64_t sample_count = viscosityBoundarySampleCount(fluid, i);
      for (std::int64_t sample = 0; sample < sample_count; ++sample) {
        std::int64_t slot, body;
        Real dx[3], volume, boundary_velocity[3], gradient[3];
        if (!viscosityBoundarySample<true>(
                fluid, parameters.weiler_tangential_distance_factor, i, sample,
                slot, body, dx, volume, boundary_velocity))
          continue;
        SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                                fluid.kernel_method);
        const Real denominator =
            dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + Real{0.01} * h2;
        const Real coefficient =
            boundaryViscosityCoefficient(fluid, boundary_dynamic_viscosity,
                                         volume, fluid.densities[i]) /
            denominator;
        addDyadicAction(gradient, dx, coefficient, boundary_velocity,
                        boundary_action);
      }
    }
    for (int component = 0; component < 3; ++component) {
      rhs[3 * i + component] =
          fluid.velocities[3 * i + component] -
          dt / fluid.densities[i] * boundary_action[component];
      guess[3 * i + component] = fluid.velocities[3 * i + component] +
                                 velocity_difference[3 * i + component];
    }
  });
}

struct ResidualProducts {
  Real squared_norm = Real{0};
  Real preconditioned = Real{0};
};

template <class Loop>
ResidualProducts initializeResidualAndNorms(
    const Real *right_hand_side, const Real *matrix_solution, Real *residual,
    std::int64_t particle_count, Loop) {
  Real residual_squared = Real{0};
  Real rhs_squared = Real{0};
  if constexpr (Loop::parallel) {
#pragma omp parallel for reduction(+ : residual_squared, rhs_squared)            \
    schedule(static, kViscosityChunk)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int component = 0; component < 3; ++component) {
        const std::int64_t index = 3 * particle + component;
        const Real value = right_hand_side[index] - matrix_solution[index];
        residual[index] = value;
        residual_squared += value * value;
        rhs_squared += right_hand_side[index] * right_hand_side[index];
      }
    }
  } else {
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int component = 0; component < 3; ++component) {
        const std::int64_t index = 3 * particle + component;
        const Real value = right_hand_side[index] - matrix_solution[index];
        residual[index] = value;
        residual_squared += value * value;
        rhs_squared += right_hand_side[index] * right_hand_side[index];
      }
    }
  }
  return {residual_squared, rhs_squared};
}

inline Real applyInverseBlock(const Real *inverse, const Real *residual,
                              int row) {
  return inverse[3 * row] * residual[0] +
         inverse[3 * row + 1] * residual[1] +
         inverse[3 * row + 2] * residual[2];
}

template <class Loop>
Real initializePreconditionedResidual(const Real *inverse_diagonal_blocks,
                                      const Real *residual,
                                      Real *preconditioned_residual,
                                      Real *search_direction,
                                      std::int64_t particle_count, Loop) {
  Real product = Real{0};
  if constexpr (Loop::parallel) {
#pragma omp parallel for reduction(+ : product) schedule(static, kViscosityChunk)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int row = 0; row < 3; ++row) {
        const std::int64_t index = 3 * particle + row;
        const Real value = applyInverseBlock(
            inverse_diagonal_blocks + 9 * particle, residual + 3 * particle,
            row);
        preconditioned_residual[index] = value;
        search_direction[index] = value;
        product += residual[index] * value;
      }
    }
  } else {
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int row = 0; row < 3; ++row) {
        const std::int64_t index = 3 * particle + row;
        const Real value = applyInverseBlock(
            inverse_diagonal_blocks + 9 * particle, residual + 3 * particle,
            row);
        preconditioned_residual[index] = value;
        search_direction[index] = value;
        product += residual[index] * value;
      }
    }
  }
  return product;
}

template <class Loop>
ResidualProducts updateSolutionResidualAndProducts(
    Real alpha, const Real *inverse_diagonal_blocks,
    const Real *search_direction, const Real *matrix_search_direction,
    Real *solution, Real *residual, Real *preconditioned_residual,
    std::int64_t particle_count, Loop) {
  Real squared_norm = Real{0};
  Real preconditioned = Real{0};
  if constexpr (Loop::parallel) {
#pragma omp parallel for reduction(+ : squared_norm, preconditioned)            \
    schedule(static, kViscosityChunk)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int component = 0; component < 3; ++component) {
        const std::int64_t index = 3 * particle + component;
        solution[index] += alpha * search_direction[index];
        residual[index] -= alpha * matrix_search_direction[index];
      }
      for (int row = 0; row < 3; ++row) {
        const std::int64_t index = 3 * particle + row;
        const Real value = applyInverseBlock(
            inverse_diagonal_blocks + 9 * particle, residual + 3 * particle,
            row);
        preconditioned_residual[index] = value;
        squared_norm += residual[index] * residual[index];
        preconditioned += residual[index] * value;
      }
    }
  } else {
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      for (int component = 0; component < 3; ++component) {
        const std::int64_t index = 3 * particle + component;
        solution[index] += alpha * search_direction[index];
        residual[index] -= alpha * matrix_search_direction[index];
      }
      for (int row = 0; row < 3; ++row) {
        const std::int64_t index = 3 * particle + row;
        const Real value = applyInverseBlock(
            inverse_diagonal_blocks + 9 * particle, residual + 3 * particle,
            row);
        preconditioned_residual[index] = value;
        squared_norm += residual[index] * residual[index];
        preconditioned += residual[index] * value;
      }
    }
  }
  return {squared_norm, preconditioned};
}

template <class Loop>
std::int64_t
applyWith(const FluidModelView &fluid, const SimulationParameters &parameters,
          Real dt, Real *accelerations, Real *velocity_difference, Real *rhs,
          Real *solution, Real *residual, Real *preconditioned_residual,
          Real *search_direction, Real *matrix_search_direction,
          Real *inverse_diagonal_blocks, Loop loop) {
  const std::int64_t particle_count = fluid.active_count;
  computeRightHandSide(fluid, parameters, dt, velocity_difference, rhs,
                       solution, loop);
  // The tolerance is relative to the viscous change, i.e. to the residual of
  // the unchanged velocity field. Relative to the right-hand side itself the
  // solve accepted its initial guess, and applied no viscosity at all,
  // whenever viscosity changed the velocity by less than that fraction in one
  // step. The floor keeps a vanishing viscous force from iterating on
  // round-off.
  matrixVectorProduct(fluid, parameters, dt, fluid.velocities,
                      matrix_search_direction, loop);
  const ResidualProducts unchanged = initializeResidualAndNorms(
      rhs, matrix_search_direction, residual, particle_count, loop);
  const Real tolerance = std::max(
      parameters.maximum_viscosity_error * std::sqrt(unchanged.squared_norm),
      Real{16} * std::numeric_limits<Real>::epsilon() *
          std::sqrt(unchanged.preconditioned));

  matrixVectorProduct(fluid, parameters, dt, solution, matrix_search_direction,
                      loop);
  ResidualProducts residual_products = initializeResidualAndNorms(
      rhs, matrix_search_direction, residual, particle_count, loop);

  // The convergence test needs the residual alone. The preconditioner only
  // changes how fast the iteration converges, never what it converges to, so
  // building it before the test is work that is thrown away whenever the
  // initial guess already satisfies the tolerance.
  //
  // With a steady viscous force the warm start often already is a solution,
  // and computeInverseDiagonal -- a full edge sweep plus a 3x3 inverse per
  // particle -- would then be paid for a loop that never runs.
  Real residual_preconditioned = Real{0};
  std::int64_t iteration = 0;
  if (parameters.maximum_viscosity_iterations > 0 &&
      std::sqrt(residual_products.squared_norm) > tolerance) {
    computeInverseDiagonal(fluid, parameters, dt, inverse_diagonal_blocks,
                           loop);
    residual_preconditioned = initializePreconditionedResidual(
        inverse_diagonal_blocks, residual, preconditioned_residual,
        search_direction, particle_count, loop);
  }
  while (iteration < parameters.maximum_viscosity_iterations &&
         std::sqrt(residual_products.squared_norm) > tolerance) {
    const Real denominator = matrixVectorProductAndInputProduct(
        fluid, parameters, dt, search_direction, matrix_search_direction, loop);
    const Real alpha = residual_preconditioned / denominator;
    residual_products = updateSolutionResidualAndProducts(
        alpha, inverse_diagonal_blocks, search_direction,
        matrix_search_direction, solution, residual, preconditioned_residual,
        particle_count, loop);
    const Real next_residual_preconditioned = residual_products.preconditioned;
    const Real beta = next_residual_preconditioned / residual_preconditioned;
    loop.particles(particle_count, [&](std::int64_t i, int) {
      for (int component = 0; component < 3; ++component)
        search_direction[3 * i + component] =
            preconditioned_residual[3 * i + component] +
            beta * search_direction[3 * i + component];
    });
    residual_preconditioned = next_residual_preconditioned;
    ++iteration;
  }

  const Real h2 = fluid.support_radius * fluid.support_radius;
  const Real boundary_dynamic_viscosity =
      wallDynamicViscosity(fluid, parameters);
  loop.particles(particle_count, [&](std::int64_t i, int thread) {
    for (int component = 0; component < 3; ++component) {
      velocity_difference[3 * i + component] =
          solution[3 * i + component] - fluid.velocities[3 * i + component];
      accelerations[3 * i + component] +=
          velocity_difference[3 * i + component] / dt;
    }
    if (boundary_dynamic_viscosity == Real{0})
      return;
    const std::int64_t sample_count = viscosityBoundarySampleCount(fluid, i);
    for (std::int64_t sample = 0; sample < sample_count; ++sample) {
      std::int64_t slot, body;
      Real dx[3], volume, boundary_velocity[3], gradient[3];
      if (!viscosityBoundarySample<true>(
              fluid, parameters.weiler_tangential_distance_factor, i, sample,
              slot, body, dx, volume, boundary_velocity))
        continue;
      SimulationKernel::gradW(dx, fluid.support_radius, gradient, fluid.sim2d,
                              fluid.kernel_method);
      const Real denominator =
          dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + Real{0.01} * h2;
      const Real velocity_delta[3] = {
          solution[3 * i] - boundary_velocity[0],
          solution[3 * i + 1] - boundary_velocity[1],
          solution[3 * i + 2] - boundary_velocity[2]};
      Real boundary_acceleration[3] = {};
      const Real coefficient =
          boundaryViscosityCoefficient(fluid, boundary_dynamic_viscosity,
                                       volume, fluid.densities[i]) /
          denominator;
      addDyadicAction(gradient, dx, coefficient, velocity_delta,
                      boundary_acceleration);
      if (fluid.body_force == nullptr || !fluid.body_dynamic[body])
        continue;
      const Real force_scale =
          -fluid.density0 * fluid.volumes[i] / fluid.densities[i];
      const Real force[3] = {force_scale * boundary_acceleration[0],
                             force_scale * boundary_acceleration[1],
                             force_scale * boundary_acceleration[2]};
      const Real *center = fluid.body_position + 3 * body;
      const Real arm[3] = {fluid.positions[3 * i] - dx[0] - center[0],
                           fluid.positions[3 * i + 1] - dx[1] - center[1],
                           fluid.positions[3 * i + 2] - dx[2] - center[2]};
      const std::int64_t base = fluid.bodyForceBase(body, thread);
      for (int component = 0; component < 3; ++component)
        fluid.body_force[base + component] += force[component];
      fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
      fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
      fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
    }
  });
  return iteration;
}

} // namespace

void ViscosityWeiler2018State::resize(std::int64_t particle_count) {
  particle_count_ = particle_count;
  velocity_difference_.resize(3 * particle_count);
  right_hand_side_.resize(3 * particle_count);
  solution_.resize(3 * particle_count);
  residual_.resize(3 * particle_count);
  preconditioned_residual_.resize(3 * particle_count);
  search_direction_.resize(3 * particle_count);
  matrix_search_direction_.resize(3 * particle_count);
  inverse_diagonal_blocks_.resize(9 * particle_count);
}

std::int64_t applyViscosityWeiler2018(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityWeiler2018Workspace &workspace) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   workspace.velocity_difference, workspace.right_hand_side,
                   workspace.solution, workspace.residual,
                   workspace.preconditioned_residual,
                   workspace.search_direction, workspace.matrix_search_direction,
                   workspace.inverse_diagonal_blocks, ParallelLoop{});
}

std::int64_t applyViscosityWeiler2018Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityWeiler2018Workspace &workspace) {
  return applyWith(fluid, parameters, time_step_size, accelerations,
                   workspace.velocity_difference, workspace.right_hand_side,
                   workspace.solution, workspace.residual,
                   workspace.preconditioned_residual,
                   workspace.search_direction, workspace.matrix_search_direction,
                   workspace.inverse_diagonal_blocks, DifferentiableLoop{});
}

} // namespace hagelslag
