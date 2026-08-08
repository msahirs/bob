#include "hagelslag/sim/_simulation_factory.h"

#include <utility>

namespace hagelslag {

std::unique_ptr<Simulation>
SimulationFactory::create(SimulationMethod method,
                          const DamBreakSceneParameters &scene_parameters,
                          std::vector<BenderBoundaryBody> dynamic_bodies,
                          const DFSPHParameters &dfsph_parameters) {
  std::unique_ptr<Simulation> simulation = SceneLoader::loadDamBreakScene(
      scene_parameters, std::move(dynamic_bodies));
  switch (method) {
  case SimulationMethod::DFSPH:
    simulation->setTimeStep(
        std::make_unique<TimeStepDFSPH>(*simulation, dfsph_parameters));
    break;
  }
  return simulation;
}

} // namespace hagelslag
