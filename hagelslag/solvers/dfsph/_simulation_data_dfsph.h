#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct SimulationDataDFSPHView {
  const Real *factors = nullptr;
  const Real *pressure_rho2 = nullptr;
  const Real *pressure_rho2_v = nullptr;
  Real *predicted_density = nullptr;
  Real *pressure_acceleration = nullptr;
  Real *body_linear_acceleration = nullptr;
  Real *body_angular_acceleration = nullptr;
};

class SimulationDataDFSPH final {
public:
  explicit SimulationDataDFSPH(std::int64_t particle_count)
      : factors_(particle_count, Real{0}),
        pressure_multipliers_(particle_count, Real{0}),
        divergence_multipliers_(particle_count, Real{0}),
        neighbor_counts_(particle_count, Real{0}),
        boundary_kernel_sums_(particle_count, Real{0}),
        accelerations_(3 * particle_count, Real{0}),
        velocity_workspace_(3 * particle_count, Real{0}),
        predicted_density_(particle_count, Real{0}),
        pressure_acceleration_(3 * particle_count, Real{0}),
        physical_pressure_(particle_count, Real{0}), diagnostics_(32, Real{0}) {
  }

  SimulationDataDFSPHView view() {
    return {factors_.data(),
            pressure_multipliers_.data(),
            divergence_multipliers_.data(),
            predicted_density_.data(),
            pressure_acceleration_.data(),
            body_linear_acceleration_.data(),
            body_angular_acceleration_.data()};
  }

  void resizeBoundaryWorkspace(std::int64_t body_count) {
    body_linear_acceleration_.resize(3 * body_count);
    body_angular_acceleration_.resize(3 * body_count);
  }

  std::vector<Real> &factors() { return factors_; }
  std::vector<Real> &pressureMultipliers() { return pressure_multipliers_; }
  std::vector<Real> &divergenceMultipliers() { return divergence_multipliers_; }
  std::vector<Real> &neighborCounts() { return neighbor_counts_; }
  std::vector<Real> &boundaryKernelSums() { return boundary_kernel_sums_; }
  std::vector<Real> &accelerations() { return accelerations_; }
  std::vector<Real> &velocityWorkspace() { return velocity_workspace_; }
  std::vector<Real> &diagnostics() { return diagnostics_; }
  const std::vector<Real> &factors() const { return factors_; }
  const std::vector<Real> &pressureMultipliers() const {
    return pressure_multipliers_;
  }
  const std::vector<Real> &divergenceMultipliers() const {
    return divergence_multipliers_;
  }
  const std::vector<Real> &neighborCounts() const { return neighbor_counts_; }
  const std::vector<Real> &diagnostics() const { return diagnostics_; }
  Real *physicalPressure(const Real *densities, std::int64_t particle_count) {
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < particle_count; ++particle) {
      physical_pressure_[particle] = pressure_multipliers_[particle] *
                                     densities[particle] * densities[particle];
    }
    return physical_pressure_.data();
  }

private:
  std::vector<Real> factors_;
  std::vector<Real> pressure_multipliers_;
  std::vector<Real> divergence_multipliers_;
  std::vector<Real> neighbor_counts_;
  std::vector<Real> boundary_kernel_sums_;
  std::vector<Real> accelerations_;
  std::vector<Real> velocity_workspace_;
  std::vector<Real> predicted_density_;
  std::vector<Real> pressure_acceleration_;
  std::vector<Real> physical_pressure_;
  std::vector<Real> body_linear_acceleration_;
  std::vector<Real> body_angular_acceleration_;
  std::vector<Real> diagnostics_;
};

} // namespace hagelslag
