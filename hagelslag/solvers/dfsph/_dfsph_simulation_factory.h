#pragma once

#include <memory>
#include <vector>

#include "hagelslag/sim/_scene_loader.h"
#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

namespace hagelslag {

// Solver-specific composition root. Scene construction remains shared; adding
// another SPH method requires a new factory in that solver module, not a new
// branch or parameter in Simulation.
class DFSPHSimulationFactory final {
public:
  static std::unique_ptr<Simulation>
  create(const DamBreakSceneParameters &scene_parameters,
         std::vector<RigidBoundaryBody> dynamic_bodies,
         const DFSPHParameters &solver_parameters);

  static std::unique_ptr<Simulation> createWithBoundaryBodies(
      const DamBreakSceneParameters &scene_parameters,
      std::vector<RigidBoundaryBody> boundary_bodies,
      const DFSPHParameters &solver_parameters);
};

} // namespace hagelslag
