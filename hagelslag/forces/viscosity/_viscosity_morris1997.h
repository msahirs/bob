#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Morris, Fox & Zhu, "Modeling Low Reynolds Number Incompressible Flows Using
// SPH", J. Comput. Phys. 136, 1997 (Eq. 22), implicit in time:
//
//     a_i = nu lap v = sum_j 2 nu V_j (v_i - v_j) W'(r_ij) / r_ij
//
// On the particle lattice this has 98.7% (2D) and 98% (3D) of the requested
// viscosity, without a calibration constant, and it sees every wavelength down
// to the particle spacing. The Monaghan form used by "standard" and
// "weiler2018" acts along the line of centres only; its usual prefactor
// 2 (dim + 2) gives 66% to 71% here.
//
// Walls are the mirrored fluid. For a velocity profile linear in the wall
// distance a the ghosts add up exactly to
//     - 2 nu |grad lambda| / a (v_i - v_wall),
// with no free parameter. boundary_viscosity / viscosity scales the tangential
// part: 1 is no-slip, 0 is free-slip.
//
// The matrix is symmetric positive definite; it conserves linear momentum and
// can only dissipate energy. It uses the wall faces of FluidModelView.
class ViscosityMorris1997State final {
public:
  void resize(std::int64_t particle_count) {
    for (std::vector<Real> *field :
         {&solution, &residual, &preconditioned, &direction, &product})
      field->resize(3 * static_cast<std::size_t>(particle_count));
    diagonal.resize(6 * static_cast<std::size_t>(particle_count));
    pair_diagonal.resize(static_cast<std::size_t>(particle_count));
  }
  std::int64_t allocatedRealCount() const {
    return static_cast<std::int64_t>(5 * solution.size() + diagonal.size() +
                                     pair_diagonal.size());
  }
  std::vector<Real> solution, residual, preconditioned, direction, product;
  std::vector<Real> diagonal; // wall blocks, xx yy zz xy xz yz
  std::vector<Real> pair_diagonal;
};

std::int64_t applyViscosityMorris1997(const FluidModelView &fluid,
                                      const SimulationParameters &parameters,
                                      Real time_step_size, Real *accelerations,
                                      ViscosityMorris1997State &state);

} // namespace hagelslag
