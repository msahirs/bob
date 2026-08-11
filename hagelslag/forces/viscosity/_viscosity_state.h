#pragma once

#include <cstdint>
#include <variant>

#include "hagelslag/forces/viscosity/_viscosity_bender2017.h"
#include "hagelslag/forces/viscosity/_viscosity_weiler2018.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Owns the workspace of the selected viscosity model. This mirrors the
// one-force-object-per-model ownership in SPlisHSPlasH without making the
// shared Simulation allocate every model's scratch arrays.
class ViscosityState final {
public:
  ViscosityState(ViscosityMethod method, std::int64_t particle_count) {
    select(method, particle_count);
  }

  void select(ViscosityMethod method, std::int64_t particle_count) {
    if (method == method_ && particle_count == particle_count_)
      return;
    method_ = method;
    particle_count_ = particle_count;
    switch (method) {
    case ViscosityMethod::Bender2017: {
      storage_.emplace<ViscosityBender2017State>();
      bender2017()->resize(particle_count);
      break;
    }
    case ViscosityMethod::Weiler2018: {
      storage_.emplace<ViscosityWeiler2018State>();
      weiler2018()->resize(particle_count);
      break;
    }
    case ViscosityMethod::Disabled:
    case ViscosityMethod::Standard:
      storage_.emplace<std::monostate>();
      break;
    }
  }

  ViscosityBender2017State *bender2017() {
    return std::get_if<ViscosityBender2017State>(&storage_);
  }
  const ViscosityBender2017State *bender2017() const {
    return std::get_if<ViscosityBender2017State>(&storage_);
  }
  ViscosityWeiler2018State *weiler2018() {
    return std::get_if<ViscosityWeiler2018State>(&storage_);
  }
  const ViscosityWeiler2018State *weiler2018() const {
    return std::get_if<ViscosityWeiler2018State>(&storage_);
  }

  std::int64_t allocatedRealCount() const {
    if (const auto *state = bender2017())
      return state->allocatedRealCount();
    if (const auto *state = weiler2018())
      return state->allocatedRealCount();
    return 0;
  }

private:
  ViscosityMethod method_ = ViscosityMethod::Disabled;
  std::int64_t particle_count_ = -1;
  std::variant<std::monostate, ViscosityBender2017State,
               ViscosityWeiler2018State>
      storage_;
};

} // namespace hagelslag
