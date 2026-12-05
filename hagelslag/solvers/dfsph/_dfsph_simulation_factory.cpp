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

std::unique_ptr<Simulation> DFSPHSimulationFactory::createWithBoundaryBodies(
    const DamBreakSceneParameters &scene_parameters,
    std::vector<RigidBoundaryBody> boundary_bodies,
    const DFSPHParameters &solver_parameters) {
  const ResolvedDamBreakScene scene =
      SceneLoader::resolveDamBreakScene(scene_parameters);
  FluidInitialState fluid = SceneLoader::sampleFluidBlock(scene.fluid_block);
  const std::int64_t fluid_particle_count = fluid.particleCount();
  std::unique_ptr<BoundaryModel> boundary_model =
      SceneLoader::createBoundaryModel(
          scene.boundary_handling_method, std::move(boundary_bodies),
          fluid_particle_count, scene.boundary_map_parameters);
  std::unique_ptr<Simulation> simulation = SceneLoader::createSimulation(
      std::move(fluid), std::move(boundary_model),
      scene.simulation_parameters, scene.initial_time_step_size,
      scene.simulation_2d);
  simulation->setTimeStep(
      std::make_unique<TimeStepDFSPH>(*simulation, solver_parameters));
  return simulation;
}

} // namespace hagelslag
