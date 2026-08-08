#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/sim/_scene_loader.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

namespace hagelslag {

enum class SimulationMethod : std::int32_t {
  DFSPH = 0,
};

class SimulationFactory final {
public:
  static std::unique_ptr<Simulation>
  create(SimulationMethod method,
         const DamBreakSceneParameters &scene_parameters,
         std::vector<BenderBoundaryBody> dynamic_bodies,
         const DFSPHParameters &dfsph_parameters);
};

} // namespace hagelslag
