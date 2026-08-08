#include "hagelslag/forces/viscosity/_viscosity.h"

#include <cmath>

#include <omp.h>

#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_neighbor_iteration.h"

// The gather schedule macro is defined in _time_step_dfsph.cpp's TU; re-derive
// the same default here so this module can be compiled independently and stay
// consistent with the rest of the solver (benchmarked static > guided).
#ifndef HAGELSLAG_GATHER_SCHEDULE
#define HAGELSLAG_GATHER_SCHEDULE static
#endif
#define HAGELSLAG_VISC_STR2(x) #x
#define HAGELSLAG_VISC_STR(x) HAGELSLAG_VISC_STR2(x)
#define HAGELSLAG_VISC_PARALLEL_FOR _Pragma(HAGELSLAG_VISC_STR(omp parallel for schedule(HAGELSLAG_GATHER_SCHEDULE)))

namespace hagelslag {
namespace {

struct ParallelParticleLoop {
  template <typename Operation>
  void operator()(std::int64_t count, const Operation &operation) const {
    HAGELSLAG_VISC_PARALLEL_FOR
    for (std::int64_t particle = 0; particle < count; ++particle) {
      operation(particle, omp_get_thread_num());
    }
  }
};

struct SerialParticleLoop {
  template <typename Operation>
  void operator()(std::int64_t count, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < count; ++particle) {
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

// Standard XSPH artificial viscosity (SPlisHSPlasH Viscosity_Standard): adds a
// velocity-difference-projected force over fluid and boundary neighbors. accel
// already holds gravity; this accumulates onto it for active particles.
template <typename ParticleLoop>
void applyStandardViscosityWith(const FluidModelView &fluid,
                                const SimulationParameters &parameters,
                                Real *accel,
                                const ParticleLoop &for_particles) {
  const int64_t n = fluid.active_count;
  const Real h2 = fluid.support_radius * fluid.support_radius;
  for_particles(n, [&](int64_t i, int thread) {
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
    for (int64_t k = 0; k < row_count; ++k) {
      const int64_t j = static_cast<int64_t>(ids[k]);
      Real dx[3];
      displacement(fluid.positions, i, j, dx);
      const Real *vg = vg_row + 3 * k;
      const Real dist2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
      const Real vel_diff[3] = {
          fluid.velocities[3 * i + 0] - fluid.velocities[3 * j + 0],
          fluid.velocities[3 * i + 1] - fluid.velocities[3 * j + 1],
          fluid.velocities[3 * i + 2] - fluid.velocities[3 * j + 2],
      };
      const Real projected =
          vel_diff[0] * dx[0] + vel_diff[1] * dx[1] + vel_diff[2] * dx[2];
      const Real coeff =
          (Real{10.0} * parameters.viscosity * fluid.density0 * projected) /
          ((fluid.densities[j] + Real{1.0e-9}) * (dist2 + Real{0.01} * h2));
      ax += coeff * vg[0];
      ay += coeff * vg[1];
      az += coeff * vg[2];
    }
    if (parameters.boundary_viscosity != Real{0}) {
      const std::int64_t boundary_count = boundaryNeighborCount(fluid, i);
      for (std::int64_t boundary_index = 0; boundary_index < boundary_count;
           ++boundary_index) {
        std::int64_t j;
        std::int64_t body;
        if (!boundaryNeighbor(fluid, i, boundary_index, j, body))
          continue;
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
          Real grad[3];
          SimulationKernel::gradW(xixk, fluid.support_radius, grad,
                                  fluid.sim2d);
          const Real r2 =
              xixk[0] * xixk[0] + xixk[1] * xixk[1] + xixk[2] * xixk[2];
          const Real projected =
              (fluid.velocities[3 * i + 0] - bv[0]) * xixk[0] +
              (fluid.velocities[3 * i + 1] - bv[1]) * xixk[1] +
              (fluid.velocities[3 * i + 2] - bv[2]) * xixk[2];
          const Real coeff =
              (Real{10.0} * parameters.boundary_viscosity * vol * projected) /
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

void applyViscosity(ViscosityMethod method, const FluidModelView &fluid,
                    const SimulationParameters &parameters, Real *accel) {
  switch (method) {
  case ViscosityMethod::Disabled:
    return;
  case ViscosityMethod::Standard:
    applyStandardViscosityWith(fluid, parameters, accel,
                               ParallelParticleLoop{});
    return;
  }
}

void applyViscositySerial(ViscosityMethod method, const FluidModelView &fluid,
                          const SimulationParameters &parameters, Real *accel) {
  switch (method) {
  case ViscosityMethod::Disabled:
    return;
  case ViscosityMethod::Standard:
    applyStandardViscosityWith(fluid, parameters, accel, SerialParticleLoop{});
    return;
  }
}

} // namespace hagelslag
