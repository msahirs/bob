#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/dfsph/_body_coupling.h"
#include "hagelslag/solvers/dfsph/_coarse_pressure.h"
#include "hagelslag/solvers/dfsph/_corrected_projection.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

struct SimulationDataDFSPHView {
  const Real *factors = nullptr;
  const Real *pressure_rho2 = nullptr;
  const Real *pressure_rho2_v = nullptr;
  Real *predicted_density = nullptr;
  Real *pressure_acceleration = nullptr;
};

// Scratch and state of the divergence_free scheme's Krylov solver. Allocated on
// first use, so the default scheme pays nothing for it.
struct DivergenceFreeWorkspace {
  CorrectedProjection projection;
  CoarsePressure coarse;
  BodyCoupling bodies;
  std::vector<Real> source, potential, scale, y, gradient, direction, product,
      scratch, multiplier, body_rate;
  std::vector<Real> response; // [n, 3] acceleration by the current pressure
  std::vector<std::uint8_t> free;
  Real velocity_eigenvalue = Real{0};
  bool hydrostatic = false; // the stored pressure includes g.x
  Real position_eigenvalue = Real{0};
  std::vector<Real> travel;
  void resize(std::size_t count) {
    for (std::vector<Real> *field :
         {&source, &potential, &scale, &y, &gradient, &direction, &product,
          &scratch, &multiplier, &body_rate})
      field->resize(count, Real{0});
    response.resize(3 * count, Real{0});
    free.resize(count, 0);
  }
};

class SimulationDataDFSPH final {
public:
  explicit SimulationDataDFSPH(std::int64_t particle_count)
      : factors_(particle_count, Real{0}),
        pressure_multipliers_(particle_count, Real{0}),
        divergence_multipliers_(particle_count, Real{0}),
        neighbor_counts_(particle_count, Real{0}),
        predicted_density_(particle_count, Real{0}),
        pressure_acceleration_(3 * particle_count, Real{0}),
        physical_pressure_(particle_count, Real{0}), diagnostics_(32, Real{0}) {
  }

  SimulationDataDFSPHView view() {
    return {factors_.data(), pressure_multipliers_.data(),
            divergence_multipliers_.data(), predicted_density_.data(),
            pressure_acceleration_.data()};
  }

  std::vector<Real> &factors() { return factors_; }
  std::vector<Real> &pressureMultipliers() { return pressure_multipliers_; }
  std::vector<Real> &divergenceMultipliers() { return divergence_multipliers_; }
  std::vector<Real> &neighborCounts() { return neighbor_counts_; }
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
  std::vector<Real> &physicalPressureStorage() { return physical_pressure_; }
  DivergenceFreeWorkspace &divergenceFreeWorkspace() {
    workspace_.resize(factors_.size());
    return workspace_;
  }

private:
  std::vector<Real> factors_;
  std::vector<Real> pressure_multipliers_;
  std::vector<Real> divergence_multipliers_;
  std::vector<Real> neighbor_counts_;
  std::vector<Real> predicted_density_;
  std::vector<Real> pressure_acceleration_;
  std::vector<Real> physical_pressure_;
  std::vector<Real> diagnostics_;
  DivergenceFreeWorkspace workspace_;
};

} // namespace hagelslag
