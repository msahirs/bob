#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Bender & Koschier, "Divergence-Free SPH for Incompressible and Viscous
// Fluids", IEEE TVCG 23(3), 2017. DOI: 10.1109/TVCG.2016.2578335.
// Layouts match SPlisHSPlasH Viscosity_Bender2017: six strain components and a
// dense 6x6 factor per fluid particle.
class ViscosityBender2017State final {
public:
  void resize(std::int64_t particle_count);
  std::int64_t allocatedRealCount() const {
    return static_cast<std::int64_t>(
        target_strain_rates_.size() + viscosity_factors_.size() +
        viscosity_multipliers_.size() + velocity_estimate_.size());
  }
  Real *targetStrainRates() { return target_strain_rates_.data(); }
  Real *viscosityFactors() { return viscosity_factors_.data(); }
  Real *viscosityMultipliers() { return viscosity_multipliers_.data(); }
  // Scratch: the PCG iteration's running velocity estimate. SPlisHSPlasH's
  // Viscosity_Bender2017::step() mutates the particle's velocity in place
  // every iteration (`vi -= impulse`), so the next iteration's residual is
  // computed from the already-corrected velocity. accelerations[] is only
  // ever integrated into velocity once per *time step*, after this force
  // returns, so the iteration needs its own running estimate here rather
  // than reusing accelerations as that state.
  Real *velocityEstimate() { return velocity_estimate_.data(); }

private:
  std::vector<Real> target_strain_rates_;
  std::vector<Real> viscosity_factors_;
  std::vector<Real> viscosity_multipliers_;
  std::vector<Real> velocity_estimate_;
};

std::int64_t applyViscosityBender2017(const FluidModelView &fluid,
                                      const SimulationParameters &parameters,
                                      Real time_step_size, Real *accelerations,
                                      Real *target_strain_rates,
                                      Real *viscosity_factors,
                                      Real *viscosity_multipliers,
                                      Real *velocity_estimate);

std::int64_t applyViscosityBender2017Replay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, Real *accelerations, Real *target_strain_rates,
    Real *viscosity_factors, Real *viscosity_multipliers,
    Real *velocity_estimate);

} // namespace hagelslag
