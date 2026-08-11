#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Non-owning, model-neutral state passed through shared SPH stages. The
// viscosity module alone interprets the selected model's buffers.
class ViscosityStateView final {
public:
  ViscosityMethod method() const { return method_; }

private:
  friend class ViscosityState;
  friend std::int64_t applySelectedViscosityReplay(const FluidModelView &,
                                                   const SimulationParameters &,
                                                   Real,
                                                   const ViscosityStateView &,
                                                   Real *);

  ViscosityMethod method_ = ViscosityMethod::Disabled;
  std::array<Real *, 8> buffers_{};
};

// Owns only the selected viscosity model. Concrete state types are hidden so
// Simulation and timestep implementations do not depend on individual models.
class ViscosityState final {
public:
  ViscosityState(ViscosityMethod method, std::int64_t particle_count);
  ~ViscosityState();
  ViscosityState(ViscosityState &&) noexcept;
  ViscosityState &operator=(ViscosityState &&) noexcept;
  ViscosityState(const ViscosityState &) = delete;
  ViscosityState &operator=(const ViscosityState &) = delete;

  void select(ViscosityMethod method, std::int64_t particle_count);
  std::int64_t allocatedRealCount() const;
  ViscosityStateView view();
  std::int64_t historyRealCount() const;
  Real *historyValues();
  const Real *historyValues() const;

private:
  friend std::int64_t applySelectedViscosity(const FluidModelView &,
                                             const SimulationParameters &, Real,
                                             ViscosityState &, Real *);
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

std::int64_t applySelectedViscosity(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real time_step_size, ViscosityState &state,
                                    Real *accelerations);

std::int64_t applySelectedViscosityReplay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, const ViscosityStateView &state, Real *accelerations);

} // namespace hagelslag
