#include "hagelslag/solvers/dfsph/_dfsph_simulation_factory.h"

#include <utility>

namespace hagelslag {

std::unique_ptr<Simulation>
DFSPHSimulationFactory::create(const DamBreakSceneParameters &scene_parameters,
                               std::vector<RigidBoundaryBody> dynamic_bodies,
                               const DFSPHParameters &solver_parameters) {
  std::unique_ptr<Simulation> simulation = SceneLoader::loadDamBreakScene(
      scene_parameters, std::move(dynamic_bodies));
  simulation->setTimeStep(
      std::make_unique<TimeStepDFSPH>(*simulation, solver_parameters));
  return simulation;
}

} // namespace hagelslag
