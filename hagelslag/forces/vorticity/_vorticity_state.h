#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

class VorticityStateView final {
public:
  VorticityMethod method() const { return method_; }
  Real *buffer(std::size_t index) const { return buffers_[index]; }

private:
  friend class VorticityState;
  friend void applySelectedVorticityReplay(const FluidModelView &,
                                           const VorticityParameters &, Real,
                                           Real *, const VorticityStateView &);
  VorticityMethod method_ = VorticityMethod::Disabled;
  std::array<Real *, 3> buffers_{};
};

class VorticityState final {
public:
  VorticityState(VorticityMethod method, std::int64_t particle_count);
  ~VorticityState();
  VorticityState(VorticityState &&) noexcept;
  VorticityState &operator=(VorticityState &&) noexcept;
  VorticityState(const VorticityState &) = delete;
  VorticityState &operator=(const VorticityState &) = delete;

  void select(VorticityMethod method, std::int64_t particle_count);
  std::int64_t allocatedRealCount() const;
  VorticityStateView view();
  std::int64_t historyRealCount() const;
  Real *historyValues();
  const Real *historyValues() const;

private:
  friend void applySelectedVorticity(const FluidModelView &,
                                     const VorticityParameters &, Real, Real *,
                                     VorticityState &);
  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

void applySelectedVorticity(const FluidModelView &fluid,
                            const VorticityParameters &parameters,
                            Real time_step_size, Real *velocities,
                            VorticityState &state);
void applySelectedVorticityReplay(const FluidModelView &fluid,
                                  const VorticityParameters &parameters,
                                  Real time_step_size, Real *velocities,
                                  const VorticityStateView &state);

} // namespace hagelslag
