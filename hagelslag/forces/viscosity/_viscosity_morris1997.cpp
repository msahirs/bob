#include "hagelslag/forces/viscosity/_viscosity_morris1997.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_edge_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Rate at which a face pulls a particle to the wall velocity. The distance is
// bounded below only to keep a particle that touches the wall finite; at 1% of
// a diameter it is bound to the wall within any practical time step anyway.
inline Real wallRate(const WallFace &face, const SimulationParameters &p) {
  const Real distance =
      std::max(face.distance, Real{0.01} * p.particle_diameter);
  return distance > Real{0} ? Real{2} * p.viscosity * face.flux / distance
                            : Real{0};
}

inline Real slipFactor(const SimulationParameters &p) {
  return p.viscosity > Real{0}
             ? std::clamp(p.boundary_viscosity / p.viscosity, Real{0}, Real{1})
             : Real{0};
}

double dot(const std::vector<Real> &a, const std::vector<Real> &b,
           const FluidModelView &fluid) {
  double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
  for (std::int64_t i = 0; i < fluid.active_count; ++i)
    sum += static_cast<double>(fluid.volumes[i]) *
           (static_cast<double>(a[3 * i]) * b[3 * i] +
            static_cast<double>(a[3 * i + 1]) * b[3 * i + 1] +
            static_cast<double>(a[3 * i + 2]) * b[3 * i + 2]);
  return sum;
}

} // namespace

std::int64_t applyViscosityMorris1997(const FluidModelView &fluid,
                                      const SimulationParameters &parameters,
                                      Real dt, Real *accelerations,
                                      ViscosityMorris1997State &state) {
  const std::int64_t count = fluid.active_count;
  if (count == 0 || !(parameters.viscosity > Real{0}) || !(dt > Real{0}))
    return 0;
  const bool walls = fluid.wall_face_offsets != nullptr;
  const Real slip = slipFactor(parameters);
  const Real strength = Real{2} * parameters.viscosity;
  state.pair_diagonal.resize(static_cast<std::size_t>(count));

  // Solve (I - dt A) x = dt a(v) + dt A (dt a_other) for the viscous velocity
  // change x, i.e. backward Euler for v + dt a_other. `accelerations` already
  // holds the other forces.
  const auto velocity = [&](std::int64_t i, int c) {
    return fluid.velocities[3 * i + c] + dt * accelerations[3 * i + c];
  };
  double velocity_scale = 0.0;
#pragma omp parallel reduction(+ : velocity_scale)
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      Real *block = state.diagonal.data() + 6 * i;
      std::fill_n(block, 6, Real{0});
      Real rate = Real{0}, change[3] = {};
      if (fluid.active[i]) {
        const Real v[3] = {velocity(i, 0), velocity(i, 1), velocity(i, 2)};
        forEachFluidEdge(
            fluid, i, [&](std::int64_t j, Real scale, const Real *) {
              const Real k = -strength * scale;
              rate += k;
              for (int c = 0; c < 3; ++c)
                change[c] += k * (velocity(j, c) - v[c]);
            });
        for (std::int64_t f = walls ? fluid.wall_face_offsets[i] : 0;
             walls && f < fluid.wall_face_offsets[i + 1]; ++f) {
          const WallFace &face = fluid.wall_faces[f];
          const Real k = wallRate(face, parameters);
          const Real *n = face.normal;
          const Real tangential = k * slip, extra = k * (Real{1} - slip);
          const Real relative[3] = {v[0] - face.velocity[0],
                                    v[1] - face.velocity[1],
                                    v[2] - face.velocity[2]};
          const Real normal =
              relative[0] * n[0] + relative[1] * n[1] + relative[2] * n[2];
          for (int c = 0; c < 3; ++c) {
            change[c] -= tangential * relative[c] + extra * normal * n[c];
            block[c] += tangential + extra * n[c] * n[c];
          }
          block[3] += extra * n[0] * n[1];
          block[4] += extra * n[0] * n[2];
          block[5] += extra * n[1] * n[2];
        }
        velocity_scale +=
            fluid.volumes[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      }
      state.pair_diagonal[i] = rate;
      for (int c = 0; c < 3; ++c) {
        state.solution[3 * i + c] = Real{0};
        state.residual[3 * i + c] = dt * change[c];
      }
      if (fluid.sim2d)
        state.residual[3 * i + 2] = Real{0};
    }
  }

  const auto precondition = [&] {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i)
      for (int c = 0; c < 3; ++c)
        state.preconditioned[3 * i + c] =
            state.residual[3 * i + c] /
            (Real{1} +
             dt * (state.pair_diagonal[i] + state.diagonal[6 * i + c]));
  };
  precondition();
  state.direction = state.preconditioned;
  double rho = dot(state.residual, state.preconditioned, fluid);
  const double initial = dot(state.residual, state.residual, fluid);
  const double roundoff = 16.0 * std::numeric_limits<Real>::epsilon();
  const double threshold = std::max(
      static_cast<double>(parameters.maximum_viscosity_error) *
          parameters.maximum_viscosity_error * initial,
      roundoff * roundoff * velocity_scale);
  double norm = initial;
  std::int64_t iteration = 0;
  while (iteration < parameters.maximum_viscosity_iterations &&
         norm > threshold) {
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid.neighborhood, count);
      const Real *d = state.direction.data();
      for (std::int64_t i = range.begin; i < range.end; ++i) {
        const Real x = d[3 * i], y = d[3 * i + 1], z = d[3 * i + 2];
        Real sx = Real{0}, sy = Real{0}, sz = Real{0};
        if (fluid.active[i])
          forEachFluidEdge(
              fluid, i, [&](std::int64_t j, Real scale, const Real *) {
                sx += scale * d[3 * j];
                sy += scale * d[3 * j + 1];
                sz += scale * d[3 * j + 2];
              });
        const Real *b = state.diagonal.data() + 6 * i;
        const Real rate = state.pair_diagonal[i];
        Real *out = state.product.data() + 3 * i;
        out[0] = x + dt * (rate * x + strength * sx + b[0] * x + b[3] * y +
                           b[4] * z);
        out[1] = y + dt * (rate * y + strength * sy + b[3] * x + b[1] * y +
                           b[5] * z);
        out[2] = z + dt * (rate * z + strength * sz + b[4] * x + b[5] * y +
                           b[2] * z);
      }
    }
    const double curvature = dot(state.direction, state.product, fluid);
    if (!(curvature > 0.0))
      break;
    const Real alpha = static_cast<Real>(rho / curvature);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k) {
      state.solution[k] += alpha * state.direction[k];
      state.residual[k] -= alpha * state.product[k];
    }
    precondition();
    const double next = dot(state.residual, state.preconditioned, fluid);
    const Real beta = static_cast<Real>(next / rho);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k)
      state.direction[k] = state.preconditioned[k] + beta * state.direction[k];
    rho = next;
    norm = dot(state.residual, state.residual, fluid);
    ++iteration;
  }

  const Real inverse_dt = Real{1} / dt;
  const bool react = walls && fluid.body_force != nullptr &&
                     fluid.body_torque != nullptr &&
                     fluid.body_dynamic != nullptr;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (react) {
      for (std::int64_t f = fluid.wall_face_offsets[i];
           f < fluid.wall_face_offsets[i + 1]; ++f) {
        const WallFace &face = fluid.wall_faces[f];
        if (!fluid.body_dynamic[face.body])
          continue;
        const Real k = wallRate(face, parameters) * fluid.density0 *
                       fluid.volumes[i];
        const Real *n = face.normal;
        const Real *center = fluid.body_position + 3 * face.body;
        Real relative[3], force[3], arm[3], normal = Real{0};
        for (int c = 0; c < 3; ++c) {
          relative[c] =
              velocity(i, c) + state.solution[3 * i + c] - face.velocity[c];
          normal += relative[c] * n[c];
        }
        for (int c = 0; c < 3; ++c) {
          force[c] =
              k * (slip * relative[c] + (Real{1} - slip) * normal * n[c]);
          arm[c] = fluid.positions[3 * i + c] - face.distance * n[c] -
                   center[c];
        }
        const std::int64_t base =
            fluid.bodyForceBase(face.body, omp_get_thread_num());
        for (int c = 0; c < 3; ++c)
          fluid.body_force[base + c] += force[c];
        fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
        fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
        fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
      }
    }
  }
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < 3 * count; ++k)
    accelerations[k] += inverse_dt * state.solution[k];
  return iteration;
}

} // namespace hagelslag
