#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

struct ViscosityWeiler2018Workspace {
  Real *velocity_difference;
  Real *right_hand_side;
  Real *solution;
  Real *residual;
  Real *preconditioned_residual;
  Real *search_direction;
  Real *matrix_search_direction;
  Real *inverse_diagonal_blocks;
};

// Weiler, Koschier, Brand, and Bender, "A Physically Consistent Implicit
// Viscosity Solver for SPH Fluids", CGF 2018. DOI: 10.1111/cgf.13349.
class ViscosityWeiler2018State final {
public:
  void resize(std::int64_t particle_count);
  std::int64_t particleCount() const { return particle_count_; }
  std::int64_t allocatedRealCount() const {
    return static_cast<std::int64_t>(
        velocity_difference_.size() + right_hand_side_.size() +
        solution_.size() + residual_.size() + preconditioned_residual_.size() +
        search_direction_.size() + matrix_search_direction_.size() +
        inverse_diagonal_blocks_.size());
  }
  ViscosityWeiler2018Workspace workspace() {
    return {velocity_difference_.data(),
            right_hand_side_.data(),
            solution_.data(),
            residual_.data(),
            preconditioned_residual_.data(),
            search_direction_.data(),
            matrix_search_direction_.data(),
            inverse_diagonal_blocks_.data()};
  }
  Real *velocityDifference() { return velocity_difference_.data(); }
  const Real *velocityDifference() const { return velocity_difference_.data(); }

private:
  std::int64_t particle_count_ = 0;
  std::vector<Real> velocity_difference_;
  std::vector<Real> right_hand_side_;
  std::vector<Real> solution_;
  std::vector<Real> residual_;
  std::vector<Real> preconditioned_residual_;
  std::vector<Real> search_direction_;
  std::vector<Real> matrix_search_direction_;
  std::vector<Real> inverse_diagonal_blocks_;
};

std::int64_t applyViscosityWeiler2018(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityWeiler2018Workspace &workspace);

std::int64_t applyViscosityWeiler2018Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations,
    const ViscosityWeiler2018Workspace &workspace);

} // namespace hagelslag
