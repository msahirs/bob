#include "hagelslag/sim/_simulation.h"

#include "hagelslag/solvers/sph/_gradient_correction.h"

#include <utility>

namespace hagelslag {

Simulation::Simulation(const Real *positions, const Real *velocities,
                       const Real *volumes, std::int64_t particle_count,
                       std::unique_ptr<BoundaryModel> boundary_model,
                       const SimulationParameters &parameters,
                       Real initial_time_step_size, bool simulation_2d)
    : fluid_model_(positions, velocities, volumes, particle_count,
                   parameters.rest_density),
      neighborhood_search_(parameters.support_radius), parameters_(parameters),
      boundary_model_(std::move(boundary_model)), simulation_2d_(simulation_2d),
      time_step_size_(initial_time_step_size),
      viscosity_state_(parameters.viscosity_method, particle_count),
      vorticity_state_(parameters.vorticity.method, particle_count) {}

Simulation::Simulation(std::vector<Real> positions,
                       std::vector<Real> velocities, std::vector<Real> volumes,
                       std::unique_ptr<BoundaryModel> boundary_model,
                       const SimulationParameters &parameters,
                       Real initial_time_step_size, bool simulation_2d)
    : fluid_model_(std::move(positions), std::move(velocities),
                   std::move(volumes), parameters.rest_density),
      neighborhood_search_(parameters.support_radius), parameters_(parameters),
      boundary_model_(std::move(boundary_model)), simulation_2d_(simulation_2d),
      time_step_size_(initial_time_step_size),
      viscosity_state_(parameters.viscosity_method,
                       fluid_model_.particleCount()),
      vorticity_state_(parameters.vorticity.method,
                       fluid_model_.particleCount()) {}

void Simulation::setTimeStep(std::unique_ptr<TimeStep> time_step) {
  time_step_ = std::move(time_step);
  time_step_->initialize();
}

void Simulation::refreshDensities() { time_step_->initialize(); }

void Simulation::step() {
  time_step_->step();
  ++step_index_;
}

std::unique_ptr<StepRecord> Simulation::recordStep() {
  std::unique_ptr<StepRecord> record = time_step_->recordStep();
  ++step_index_;
  return record;
}

void Simulation::updateWallFaces() {
  wall_faces_.update(fluidModelView(), *boundary_model_);
  has_wall_faces_ = true;
}

FluidModelView Simulation::fluidModelView() const {
  FluidModelView view;
  view.positions = fluid_model_.positions();
  view.velocities = fluid_model_.velocities();
  view.densities = fluid_model_.densities();
  view.volumes = fluid_model_.volumes();
  view.active = fluid_model_.active();
  view.capacity = fluid_model_.particleCount();
  view.active_count = fluid_model_.activeParticleCount();
  view.density0 = parameters_.rest_density;
  view.support_radius = parameters_.support_radius;
  view.sim2d = simulation_2d_;
  view.kernel_method = parameters_.kernel_method;
  view.neighborhood = neighborhood_search_.neighborhoodData();
  view.gradient_correction_enabled = parameters_.gradient_correction_enabled;
  if (parameters_.gradient_correction_enabled &&
      static_cast<std::int64_t>(gradient_correction_matrices_.size()) >=
          kCorrectionMatrixStride * fluid_model_.particleCount()) {
    view.gradient_correction_matrices = gradient_correction_matrices_.data();
  }
  if (has_wall_faces_) {
    view.wall_face_offsets = wall_faces_.offsets();
    view.wall_faces = wall_faces_.faces();
  }
  boundary_model_->addToFluidModelView(view);
  return view;
}

} // namespace hagelslag
