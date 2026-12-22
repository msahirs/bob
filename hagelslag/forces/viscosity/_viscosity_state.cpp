#include "hagelslag/forces/viscosity/_viscosity_state.h"

#include <utility>
#include <variant>

#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"
#include "hagelslag/forces/viscosity/_viscosity_morris1997.h"
#include "hagelslag/forces/viscosity/_viscosity_standard.h"
#include "hagelslag/forces/viscosity/_viscosity_takahashi2015.h"
#include "hagelslag/forces/viscosity/_viscosity_weiler2018.h"

namespace hagelslag {

class ViscosityState::Implementation final {
public:
  ViscosityMethod method = ViscosityMethod::Disabled;
  std::int64_t particle_count = -1;
  std::variant<std::monostate, ViscosityBender2017State,
               ViscosityWeiler2018State, ViscosityTakahashi2015State,
               ViscosityMorris1997State>
      storage;
};

ViscosityState::ViscosityState(ViscosityMethod method,
                               std::int64_t particle_count)
    : implementation_(std::make_unique<Implementation>()) {
  select(method, particle_count);
}

ViscosityState::~ViscosityState() = default;
ViscosityState::ViscosityState(ViscosityState &&) noexcept = default;
ViscosityState &ViscosityState::operator=(ViscosityState &&) noexcept = default;

void ViscosityState::select(ViscosityMethod method,
                            std::int64_t particle_count) {
  if (method == implementation_->method &&
      particle_count == implementation_->particle_count)
    return;
  implementation_->method = method;
  implementation_->particle_count = particle_count;
  switch (method) {
  case ViscosityMethod::Bender2017: {
    implementation_->storage.emplace<ViscosityBender2017State>();
    std::get<ViscosityBender2017State>(implementation_->storage)
        .resize(particle_count);
    return;
  }
  case ViscosityMethod::Weiler2018: {
    implementation_->storage.emplace<ViscosityWeiler2018State>();
    std::get<ViscosityWeiler2018State>(implementation_->storage)
        .resize(particle_count);
    return;
  }
  case ViscosityMethod::Takahashi2015: {
    implementation_->storage.emplace<ViscosityTakahashi2015State>();
    std::get<ViscosityTakahashi2015State>(implementation_->storage)
        .resize(particle_count);
    return;
  }
  case ViscosityMethod::Morris1997: {
    implementation_->storage.emplace<ViscosityMorris1997State>();
    std::get<ViscosityMorris1997State>(implementation_->storage)
        .resize(particle_count);
    return;
  }
  case ViscosityMethod::Disabled:
  case ViscosityMethod::Standard:
    implementation_->storage.emplace<std::monostate>();
    return;
  }
  __builtin_unreachable();
}

std::int64_t ViscosityState::allocatedRealCount() const {
  if (const auto *state =
          std::get_if<ViscosityBender2017State>(&implementation_->storage))
    return state->allocatedRealCount();
  if (const auto *state =
          std::get_if<ViscosityWeiler2018State>(&implementation_->storage))
    return state->allocatedRealCount();
  if (const auto *state =
          std::get_if<ViscosityTakahashi2015State>(&implementation_->storage))
    return state->allocatedRealCount();
  if (const auto *state =
          std::get_if<ViscosityMorris1997State>(&implementation_->storage))
    return state->allocatedRealCount();
  return 0;
}

ViscosityStateView ViscosityState::view() {
  ViscosityStateView result;
  result.method_ = implementation_->method;
  if (auto *state =
          std::get_if<ViscosityBender2017State>(&implementation_->storage)) {
    result.buffers_[0] = state->targetStrainRates();
    result.buffers_[1] = state->viscosityFactors();
    result.buffers_[2] = state->viscosityMultipliers();
    result.buffers_[3] = state->velocityEstimate();
  } else if (auto *state = std::get_if<ViscosityTakahashi2015State>(
                 &implementation_->storage)) {
    const ViscosityTakahashi2015Workspace workspace = state->workspace();
    result.buffers_ = {workspace.viscous_stress,
                       workspace.acceleration,
                       workspace.right_hand_side,
                       workspace.solution,
                       workspace.residual,
                       workspace.search_direction,
                       workspace.matrix_search_direction,
                       nullptr};
  } else if (auto *state = std::get_if<ViscosityWeiler2018State>(
                 &implementation_->storage)) {
    const ViscosityWeiler2018Workspace workspace = state->workspace();
    result.buffers_ = {workspace.velocity_difference,
                       workspace.right_hand_side,
                       workspace.solution,
                       workspace.residual,
                       workspace.preconditioned_residual,
                       workspace.search_direction,
                       workspace.matrix_search_direction,
                       workspace.inverse_diagonal_blocks};
  }
  return result;
}

std::int64_t ViscosityState::historyRealCount() const {
  const auto *state =
      std::get_if<ViscosityWeiler2018State>(&implementation_->storage);
  return state == nullptr ? 0 : 3 * state->particleCount();
}

Real *ViscosityState::historyValues() {
  auto *state =
      std::get_if<ViscosityWeiler2018State>(&implementation_->storage);
  return state == nullptr ? nullptr : state->velocityDifference();
}

const Real *ViscosityState::historyValues() const {
  const auto *state =
      std::get_if<ViscosityWeiler2018State>(&implementation_->storage);
  return state == nullptr ? nullptr : state->velocityDifference();
}

std::int64_t applySelectedViscosity(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real time_step_size, ViscosityState &state,
                                    Real *accelerations) {
  state.select(parameters.viscosity_method, fluid.capacity);
  switch (parameters.viscosity_method) {
  case ViscosityMethod::Disabled:
    return 1;
  case ViscosityMethod::Standard:
    applyViscosityStandard(fluid, parameters, accelerations);
    return 1;
  case ViscosityMethod::Bender2017: {
    auto &selected =
        std::get<ViscosityBender2017State>(state.implementation_->storage);
    return applyViscosityBender2017(fluid, parameters, time_step_size,
                                    accelerations, selected.targetStrainRates(),
                                    selected.viscosityFactors(),
                                    selected.viscosityMultipliers(),
                                    selected.velocityEstimate());
  }
  case ViscosityMethod::Weiler2018:
    return applyViscosityWeiler2018(
        fluid, parameters, time_step_size, accelerations,
        std::get<ViscosityWeiler2018State>(state.implementation_->storage)
            .workspace());
  case ViscosityMethod::Takahashi2015:
    return applyViscosityTakahashi2015(
        fluid, parameters, time_step_size, accelerations,
        std::get<ViscosityTakahashi2015State>(state.implementation_->storage)
            .workspace());
  case ViscosityMethod::Morris1997:
    return applyViscosityMorris1997(
        fluid, parameters, time_step_size, accelerations,
        std::get<ViscosityMorris1997State>(state.implementation_->storage));
  }
  __builtin_unreachable();
}

std::int64_t applySelectedViscosityReplay(
    const FluidModelView &fluid, const SimulationParameters &parameters,
    Real time_step_size, const ViscosityStateView &state, Real *accelerations) {
  switch (state.method_) {
  case ViscosityMethod::Disabled:
    return 1;
  case ViscosityMethod::Standard:
    applyViscosityStandardReplay(fluid, parameters, accelerations);
    return 1;
  case ViscosityMethod::Bender2017:
    return applyViscosityBender2017Replay(fluid, parameters, time_step_size,
                                          accelerations, state.buffers_[0],
                                          state.buffers_[1], state.buffers_[2],
                                          state.buffers_[3]);
  case ViscosityMethod::Weiler2018: {
    const ViscosityWeiler2018Workspace workspace{
        state.buffers_[0], state.buffers_[1], state.buffers_[2],
        state.buffers_[3], state.buffers_[4], state.buffers_[5],
        state.buffers_[6], state.buffers_[7]};
    return applyViscosityWeiler2018Replay(fluid, parameters, time_step_size,
                                          accelerations, workspace);
  }
  case ViscosityMethod::Takahashi2015: {
    const ViscosityTakahashi2015Workspace workspace{
        state.buffers_[0], state.buffers_[1], state.buffers_[2],
        state.buffers_[3], state.buffers_[4], state.buffers_[5],
        state.buffers_[6]};
    return applyViscosityTakahashi2015Replay(fluid, parameters, time_step_size,
                                             accelerations, workspace);
  }
  case ViscosityMethod::Morris1997:
    // recordStep() rejects it.
    return 0;
  }
  __builtin_unreachable();
}

} // namespace hagelslag
