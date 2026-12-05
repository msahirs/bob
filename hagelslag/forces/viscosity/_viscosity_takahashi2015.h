#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Takahashi, Dobashi, Fujishiro, Nishita & Lin, "Implicit Formulation for
// SPH-based Viscous Fluids", CGF 34(2), 2015. Ported from SPlisHSPlasH
// Viscosity_Takahashi2015.
//
// Solves the backward-Euler system (Westhofen, Jeske & Bender, SCA 2023,
// Eq. 35)
//     v^(t+dt) = v* + 2 nu dt / rho_i * div(E_i(v^(t+dt)))
// as (I - dt A) v = v* with a matrix-free conjugate gradient, where A is the
// viscous acceleration operator built from two SPH passes:
//     grad v_i  = sum_j (m_j/rho_j) (v_j - v_i) gradW_ij^T          (Eq. 37)
//     div E_i   = sum_j m_j (E_i/rho_i^2 + E_j/rho_j^2) gradW_ij    (Eq. 36)
// This is the model the paper's Sec. 5.2 analyses and the one its Rotating
// Cubes experiment (Sec. 6, Fig. 6) uses; the RKPM gradient correction
// replaces the two gradients above with Eq. 39 and Eq. 38 respectively.
struct ViscosityTakahashi2015Workspace {
  Real *viscous_stress;   // [n, 9] row-major 3x3 per particle
  Real *acceleration;     // [n, 3]
  Real *right_hand_side;  // [n, 3]
  Real *solution;         // [n, 3]
  Real *residual;         // [n, 3]
  Real *search_direction; // [n, 3]
  Real *matrix_search_direction; // [n, 3]
};

class ViscosityTakahashi2015State final {
public:
  void resize(std::int64_t particle_count);
  std::int64_t particleCount() const { return particle_count_; }
  std::int64_t allocatedRealCount() const {
    return static_cast<std::int64_t>(
        viscous_stress_.size() + acceleration_.size() +
        right_hand_side_.size() + solution_.size() + residual_.size() +
        search_direction_.size() + matrix_search_direction_.size());
  }
  ViscosityTakahashi2015Workspace workspace() {
    return {viscous_stress_.data(),   acceleration_.data(),
            right_hand_side_.data(),  solution_.data(),
            residual_.data(),         search_direction_.data(),
            matrix_search_direction_.data()};
  }

private:
  std::int64_t particle_count_ = 0;
  std::vector<Real> viscous_stress_;
  std::vector<Real> acceleration_;
  std::vector<Real> right_hand_side_;
  std::vector<Real> solution_;
  std::vector<Real> residual_;
  std::vector<Real> search_direction_;
  std::vector<Real> matrix_search_direction_;
};

std::int64_t applyViscosityTakahashi2015(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityTakahashi2015Workspace &workspace);

std::int64_t applyViscosityTakahashi2015Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityTakahashi2015Workspace &workspace);

} // namespace hagelslag
