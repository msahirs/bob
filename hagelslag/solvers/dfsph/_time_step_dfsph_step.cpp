#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <array>

#include <omp.h>

#include "hagelslag/sim/_simulation.h"
#include "hagelslag/solvers/dfsph/_step_record_dfsph.h"

namespace hagelslag {

TimeStepDFSPH::TimeStepDFSPH(Simulation &simulation,
                             const DFSPHParameters &parameters)
    : TimeStep(simulation), parameters_(parameters),
      simulation_data_(simulation.fluidModel().particleCount()) {}

void TimeStepDFSPH::step() {
  FluidModel &model = simulation_.fluidModel();
  const SimulationParameters &simulation_parameters = simulation_.parameters();
  const std::int64_t particle_count = model.particleCount();
  const std::int64_t active_particle_count = model.activeParticleCount();
  const Real time_step_size = simulation_.timeStepSize();
  std::vector<Real> &diagnostics = simulation_data_.diagnostics();
  std::fill(diagnostics.begin(), diagnostics.end(), Real{0});
  const double sort_start = omp_get_wtime();
  const bool sorted = sortParticles();
  diagnostics[20] = static_cast<Real>(omp_get_wtime() - sort_start);
  diagnostics[11] = sorted ? Real{1} : Real{0};
  BoundaryModel &boundary_model = simulation_.boundaryModel();
  if (active_step_record_ != nullptr) {
    active_step_record_->captureInitialState(simulation_.fluidModelView());
  }
  boundary_model.update(model, diagnostics.data());
  boundary_model.beginFluidStep();
  const double density_start = omp_get_wtime();
  updateDensityAndFactor();
  diagnostics[3] = std::max(
      Real{0}, static_cast<Real>(omp_get_wtime() - density_start) -
                   diagnostics[0]);
  if (active_step_record_ != nullptr) {
    const auto *weiler2018 = simulation_.viscosityState().weiler2018();
    active_step_record_->capture(simulation_.fluidModelView(), boundary_model,
                                 simulation_data_,
                                 weiler2018 == nullptr
                                     ? nullptr
                                     : weiler2018->velocityDifference());
  }
  FluidModelView fluid = simulation_.fluidModelView();

  const DFSPHProjectionParameters divergence_parameters{
      parameters_.maximum_divergence_iterations,
      parameters_.minimum_divergence_iterations,
      parameters_.maximum_divergence_error_percent, parameters_.relaxation,
      parameters_.divergence_warmstart};
  const double divergence_start = omp_get_wtime();
  divergenceSolve(
      fluid, simulation_data_.view(), time_step_size, divergence_parameters,
      simulation_data_.neighborCounts().data(), model.velocities(),
      simulation_data_.divergenceMultipliers().data(), diagnostics.data());
  diagnostics[14] = static_cast<Real>(omp_get_wtime() - divergence_start);
  boundary_model.accumulateFluidReaction();

  fluid = simulation_.fluidModelView();
  const double non_pressure_start = omp_get_wtime();
  computeNonPressureForces(fluid, simulation_parameters, time_step_size,
                           simulation_.viscosityState(),
                           simulation_data_.accelerations().data(),
                           diagnostics.data());
  diagnostics[15] = static_cast<Real>(omp_get_wtime() - non_pressure_start);

  Real next_time_step_size = time_step_size;
  const double cfl_start = omp_get_wtime();
  updateTimeStepSizeCFL(
      model.velocities(), simulation_data_.accelerations().data(),
      model.active(), active_particle_count,
      boundary_model.maximumPointVelocitySquared(), time_step_size,
      simulation_parameters, &next_time_step_size, diagnostics.data());
  diagnostics[16] = static_cast<Real>(omp_get_wtime() - cfl_start);
  boundary_model.accumulateFluidReaction();

#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < active_particle_count; ++i) {
    for (int component = 0; component < 3; ++component) {
      model.velocities()[3 * i + component] +=
          time_step_size * simulation_data_.accelerations()[3 * i + component];
    }
  }

  const DFSPHProjectionParameters pressure_parameters{
      parameters_.maximum_pressure_iterations,
      parameters_.minimum_pressure_iterations,
      parameters_.maximum_density_error_percent, parameters_.relaxation,
      parameters_.pressure_warmstart};
  fluid = simulation_.fluidModelView();
  const double pressure_start = omp_get_wtime();
  pressureSolve(fluid, simulation_data_.view(), time_step_size,
                pressure_parameters, model.velocities(),
                simulation_data_.pressureMultipliers().data(),
                diagnostics.data());
  diagnostics[17] = static_cast<Real>(omp_get_wtime() - pressure_start);
  boundary_model.accumulateFluidReaction();

  const double integration_start = omp_get_wtime();
  integrate(model.positions(), model.velocities(), model.densities(),
            model.volumes(), simulation_data_.pressureMultipliers().data(),
            simulation_data_.divergenceMultipliers().data(), model.active(),
            particle_count, active_particle_count, time_step_size,
            model.positions(), model.velocities(), model.densities(),
            model.volumes(),
            simulation_data_.pressureMultipliers().data(),
            simulation_data_.divergenceMultipliers().data(), model.active(),
            diagnostics.data(), simulation_.is2D());
  diagnostics[19] = static_cast<Real>(omp_get_wtime() - integration_start);
  boundary_model.integrateRigidBodies(
      time_step_size, simulation_parameters.gravity,
      simulation_parameters.boundary_contact_tolerance,
      static_cast<int>(
          simulation_parameters.maximum_boundary_contact_iterations),
      diagnostics.data());
  diagnostics[18] = diagnostics[19] + diagnostics[20];
  simulation_.setTimeStepSize(next_time_step_size);
  if (active_step_record_ != nullptr) {
    active_step_record_->complete(static_cast<std::int64_t>(diagnostics[4]),
                                  static_cast<std::int64_t>(diagnostics[8]));
  }
}

std::unique_ptr<StepRecord> TimeStepDFSPH::recordStep() {
  auto record = std::make_unique<DFSPHStepRecord>(
      simulation_.parameters(), parameters_, simulation_.timeStepSize());
  active_step_record_ = record.get();
  step();
  active_step_record_ = nullptr;
  return record;
}

void TimeStepDFSPH::initialize() {
  std::vector<Real> &diagnostics = simulation_data_.diagnostics();
  std::fill(diagnostics.begin(), diagnostics.end(), Real{0});
  sortParticles();
  simulation_.boundaryModel().update(simulation_.fluidModel(),
                                     diagnostics.data());
  updateDensityAndFactor();
}

bool TimeStepDFSPH::sortParticles() {
  if (active_step_record_ != nullptr)
    return false;
  FluidModel &model = simulation_.fluidModel();
  NeighborhoodSearch &neighborhood_search = simulation_.neighborhoodSearch();
  const std::array<Real *, 4> scalar_fields = {
      model.densities(), model.volumes(),
      simulation_data_.pressureMultipliers().data(),
      simulation_data_.divergenceMultipliers().data()};
  if (auto *weiler2018 = simulation_.viscosityState().weiler2018()) {
    const std::array<Real *, 2> vector_fields = {
        model.velocities(), weiler2018->velocityDifference()};
    return neighborhood_search.sort(
        model.activeParticleCount(), simulation_.stepIndex(),
        simulation_.parameters().sort_interval, model.positions(),
        scalar_fields, vector_fields);
  }
  const std::array<Real *, 1> vector_fields = {model.velocities()};
  return neighborhood_search.sort(
      model.activeParticleCount(), simulation_.stepIndex(),
      simulation_.parameters().sort_interval, model.positions(), scalar_fields,
      vector_fields);
}

void TimeStepDFSPH::updateDensityAndFactor() {
  FluidModel &model = simulation_.fluidModel();
  NeighborhoodSearch &neighborhood_search = simulation_.neighborhoodSearch();
  BoundaryModel &boundary_model = simulation_.boundaryModel();
  const std::int64_t active_particle_count = model.activeParticleCount();
  std::vector<Real> &diagnostics = simulation_data_.diagnostics();
  const NeighborhoodSearchStatistics search_statistics =
      neighborhood_search.findNeighbors(
          model.positions(), active_particle_count,
          boundary_model.pointSetPositions(), boundary_model.pointSetSize(),
          boundary_model.usesPointSetNeighborhoodSearch());
  diagnostics[0] = static_cast<Real>(search_statistics.elapsed_seconds);
  diagnostics[2] = static_cast<Real>(search_statistics.thread_count);
  diagnostics[12] =
      static_cast<Real>(search_statistics.boundary_particle_count);

  MutableNeighborhoodData mutable_neighborhood =
      neighborhood_search.prepareNeighborhoodData(active_particle_count);
  FluidModelView fluid = simulation_.fluidModelView();
  computeDensitiesAndNeighborhoodData(
      fluid, model.densities(), simulation_data_.neighborCounts().data(),
      mutable_neighborhood.fluid_volume_gradient);
  computeDFSPHFactor(simulation_.fluidModelView(),
                     simulation_data_.factors().data());
}

} // namespace hagelslag
