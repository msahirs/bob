#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_real.h"

namespace hagelslag {

enum class VorticityMethod : std::int32_t {
  Disabled = 0,
  Liu2021 = 1,
};

struct VorticityParameters {
  VorticityMethod method = VorticityMethod::Disabled;
  Real refinement_coefficient = Real{1};
  Real kinematic_viscosity = Real{0.05};
};

} // namespace hagelslag
