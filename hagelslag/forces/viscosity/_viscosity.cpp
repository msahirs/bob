#include "hagelslag/forces/viscosity/_viscosity.h"

#include "hagelslag/solvers/dfsph/_kernels.h"
#include "hagelslag/solvers/dfsph/_neighbor_iteration.h"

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

// Standard XSPH artificial viscosity (SPlisHSPlasH Viscosity_Standard): adds a
// velocity-difference-projected force over fluid and boundary neighbors. accel
// already holds gravity; this accumulates onto it for active particles.
void ApplyStandardViscosity(
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    const SolverConfig& config,
    Real* accel) {
  const int64_t n = fluid.active_count;
  const Real h2 = fluid.support_radius * fluid.support_radius;
  HAGELSLAG_VISC_PARALLEL_FOR
  for (int64_t i = 0; i < n; ++i) {
    if (!fluid.active[i]) continue;
    Real ax = Real{0.0}, ay = Real{0.0}, az = Real{0.0};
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
    accel[3 * i + 0] += ax;
    accel[3 * i + 1] += ay;
    accel[3 * i + 2] += az;
  }
}

}  // namespace

void ApplyViscosity(
    int64_t method_id,
    const FluidModelView& fluid,
    CompactNSearch::PointSet const& ps,
    const SolverConfig& config,
    Real* accel) {
  switch (method_id) {
    case 0:  // none
      return;
    case 1:  // standard XSPH
    default:
      ApplyStandardViscosity(fluid, ps, config, accel);
      return;
  }
}

}  // namespace hagelslag
