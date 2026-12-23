#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include <omp.h>

#include "hagelslag/sim/_simulation.h"
#include "hagelslag/solvers/dfsph/_step_record_dfsph.h"
#include "hagelslag/solvers/sph/_gradient_correction.h"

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
  diagnostics[3] =
      std::max(Real{0}, static_cast<Real>(omp_get_wtime() - density_start) -
                            diagnostics[0]);
  if (usesWallFaces())
    simulation_.updateWallFaces();
  if (parameters_.divergence_free_scheme) {
    stepDivergenceFree();
    return;
  }
  last_time_step_size_ = time_step_size;
  if (active_step_record_ != nullptr) {
    active_step_record_->capture(simulation_.fluidModelView(), boundary_model,
                                 simulation_data_, simulation_.vorticityState(),
                                 simulation_.viscosityState());
  }
  FluidModelView fluid = simulation_.fluidModelView();

  const DFSPHProjectionParameters divergence_parameters{
      parameters_.maximum_divergence_iterations,
      parameters_.minimum_divergence_iterations,
      parameters_.maximum_divergence_error_percent, parameters_.relaxation,
      parameters_.divergence_warmstart, parameters_.free_surface};
  const double divergence_start = omp_get_wtime();
  divergenceSolve(
      fluid, simulation_data_.view(), time_step_size, divergence_parameters,
      simulation_data_.neighborCounts().data(), model.velocities(),
      simulation_data_.divergenceMultipliers().data(), diagnostics.data());
  diagnostics[14] = static_cast<Real>(omp_get_wtime() - divergence_start);
  boundary_model.accumulateFluidReaction();

  // The mirrored wall velocities that hold no-slip depend on the current
  // fluid velocities, so they are refreshed here, after the divergence solve
  // has updated them and immediately before the viscous term consumes them.
  boundary_model.updateNoSlipVelocities(simulation_.fluidModelView());

  fluid = simulation_.fluidModelView();
  const double non_pressure_start = omp_get_wtime();
  computeNonPressureForces(fluid, simulation_parameters, time_step_size,
                           model.velocities(), simulation_.vorticityState(),
                           simulation_.viscosityState(), model.accelerations(),
                           diagnostics.data());
  diagnostics[15] = static_cast<Real>(omp_get_wtime() - non_pressure_start);

  Real next_time_step_size = time_step_size;
  const double cfl_start = omp_get_wtime();
  updateTimeStepSizeCFL(model.velocities(), model.accelerations(),
                        model.active(), active_particle_count,
                        std::max(boundary_model.maximumPointVelocitySquared(),
                                 gravitySpeedSquared()),
                        time_step_size, simulation_parameters,
                        &next_time_step_size, diagnostics.data());
  diagnostics[16] = static_cast<Real>(omp_get_wtime() - cfl_start);
  // Distance the fastest particle can have covered since the last sort. Once
  // it reaches a support radius the spatial ordering no longer matches the
  // geometry and the neighbour gathers start missing cache.
  motion_since_sort_ += diagnostics[7] * time_step_size;
  boundary_model.accumulateFluidReaction();

#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < active_particle_count; ++i) {
    for (int component = 0; component < 3; ++component) {
      model.velocities()[3 * i + component] +=
          time_step_size * model.accelerations()[3 * i + component];
    }
  }

  const DFSPHProjectionParameters pressure_parameters{
      parameters_.maximum_pressure_iterations,
      parameters_.minimum_pressure_iterations,
      parameters_.maximum_density_error_percent, parameters_.relaxation,
      parameters_.pressure_warmstart, parameters_.free_surface};
  fluid = simulation_.fluidModelView();
  const double pressure_start = omp_get_wtime();
  pressureSolve(fluid, simulation_data_.view(), time_step_size,
                pressure_parameters, model.velocities(),
                simulation_data_.pressureMultipliers().data(),
                diagnostics.data());
  diagnostics[17] = static_cast<Real>(omp_get_wtime() - pressure_start);
  boundary_model.limitWallApproach(simulation_.fluidModelView(), time_step_size,
                                   model.velocities());
  boundary_model.accumulateFluidReaction();

  const double integration_start = omp_get_wtime();
  integrate(model.positions(), model.velocities(), model.densities(),
            model.volumes(), model.active(), particle_count,
            active_particle_count, time_step_size, model.positions(),
            model.velocities(), model.densities(), model.volumes(),
            model.active(), diagnostics.data(), simulation_.is2D());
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

Real *TimeStepDFSPH::physicalPressure() {
  const std::int64_t count = simulation_.fluidModel().particleCount();
  const Real rest_density = simulation_.fluidModel().restDensity();
  const Real *density_multipliers =
      simulation_data_.pressureMultipliers().data();
  const Real *divergence_multipliers =
      simulation_data_.divergenceMultipliers().data();
  Real *pressure = simulation_data_.physicalPressureStorage().data();
  const Real dt = last_time_step_size_;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (parameters_.divergence_free_scheme) {
      // The projection multiplier is kappa = p / rho0 itself.
      pressure[i] = rest_density * density_multipliers[i];
    } else {
      // Stored as kappa_density dt^2 and kappa_divergence dt.
      pressure[i] = dt > Real{0}
                        ? rest_density * (density_multipliers[i] / (dt * dt) +
                                          divergence_multipliers[i] / dt)
                        : Real{0};
    }
  }
  return pressure;
}

bool TimeStepDFSPH::usesWallFaces() const {
  return parameters_.divergence_free_scheme ||
         simulation_.parameters().viscosity_method ==
             ViscosityMethod::Morris1997;
}

Real TimeStepDFSPH::gravitySpeedSquared() const {
  const FluidModel &model = simulation_.fluidModel();
  const std::int64_t count = model.activeParticleCount();
  const SimulationParameters &parameters = simulation_.parameters();
  const Real gravity[3] = {parameters.gravity[0], parameters.gravity[1],
                           simulation_.is2D() ? Real{0}
                                              : parameters.gravity[2]};
  const Real *positions = model.positions();
  Real highest = std::numeric_limits<Real>::lowest();
  Real lowest = std::numeric_limits<Real>::max();
#pragma omp parallel for schedule(static) reduction(max : highest)             \
    reduction(min : lowest)
  for (std::int64_t i = 0; i < count; ++i) {
    const Real depth = gravity[0] * positions[3 * i] +
                       gravity[1] * positions[3 * i + 1] +
                       gravity[2] * positions[3 * i + 2];
    highest = std::max(highest, depth);
    lowest = std::min(lowest, depth);
  }
  // depth = g . x already carries |g|.
  return count > 0 ? Real{2} * (highest - lowest) : Real{0};
}

std::unique_ptr<StepRecord> TimeStepDFSPH::recordStep() {
  if (parameters_.divergence_free_scheme) {
    throw std::logic_error(
        "record_step is only differentiable for scheme='dfsph'");
  }
  if (simulation_.parameters().viscosity_method ==
      ViscosityMethod::Morris1997) {
    throw std::logic_error(
        "record_step does not support viscosity_method='morris1997'");
  }
  if (simulation_.parameters().gradient_correction_enabled) {
    throw std::logic_error(
        "record_step does not support gradient_correction");
  }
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
  std::array<Real *, 3> vector_fields = {model.velocities(), nullptr, nullptr};
  std::size_t vector_field_count = 1;
  if (Real *vorticity_history = simulation_.vorticityState().historyValues())
    vector_fields[vector_field_count++] = vorticity_history;
  if (Real *viscosity_history = simulation_.viscosityState().historyValues())
    vector_fields[vector_field_count++] = viscosity_history;
  const bool sorted = neighborhood_search.sort(
      model.activeParticleCount(), simulation_.stepIndex(),
      simulation_.parameters().sort_interval, motion_since_sort_,
      simulation_.parameters().support_radius, model.positions(), scalar_fields,
      std::span<Real *const>(vector_fields.data(), vector_field_count),
      new_to_old_);
  if (sorted) {
    motion_since_sort_ = Real{0};
    simulation_data_.divergenceFreeWorkspace().projection.reorder(
        new_to_old_);
    simulation_data_.divergenceFreeWorkspace().coarse.reorder(new_to_old_);
  }
  return sorted;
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

  // A volume map keeps one contact per (body, particle) rather than a
  // neighbour list, so its gradient buffer has to be sized from the body count.
  const std::int64_t boundary_slot_count =
      boundary_model.usesPointSetNeighborhoodSearch()
          ? 0
          : boundary_model.bodyCount() * active_particle_count;
  MutableNeighborhoodData mutable_neighborhood =
      neighborhood_search.prepareNeighborhoodData(
          active_particle_count, simulation_.kernelGradients(),
          simulation_.kernelGradientScales(), boundary_slot_count,
          simulation_.parameters().gradient_correction_enabled);
  FluidModelView fluid = simulation_.fluidModelView();
  // The factor is assembled inside the density traversal, reusing each
  // particle's neighbour row and the boundary gradients the density pass has
  // just written for that same particle instead of streaming them again.
  //
  // This holds with the RKPM gradient correction on as well. The correction
  // does read fluid.densities[j] for *neighbours* j, which the density pass
  // writes -- but it is not downstream of the factor and the factor is not
  // downstream of it. The factor reads only the *uncorrected* boundary
  // gradient cache and its own fluid row, and the correction reads no factor,
  // so the two are independent and only their original program order made
  // them look otherwise. What the correction genuinely requires is that the
  // whole density pass has finished, which it has when the call returns.
  //
  // Sec. 5.1 corrects the boundary pressure force alone (Eq. 32 -> Eq. 34);
  // the DFSPH factor and the density-change predictor stay on the
  // uncorrected gradient on purpose -- see NeighborhoodData for why feeding
  // the corrected gradient into the density-change predictor breaks the
  // solve.
  computeDensitiesAndDFSPHFactor(
      fluid, model.densities(), simulation_data_.neighborCounts().data(),
      mutable_neighborhood.fluid_volume_gradient,
      mutable_neighborhood.fluid_volume_gradient_scale,
      mutable_neighborhood.boundary_volume_gradient,
      simulation_data_.factors().data());
  if (simulation_.parameters().gradient_correction_enabled) {
    std::vector<Real> &correction_matrices =
        simulation_.gradientCorrectionMatrices();
    correction_matrices.resize(kCorrectionMatrixStride * model.particleCount());
    computeGradientCorrectionMatrices(simulation_.fluidModelView(),
                                      correction_matrices.data());
    // Sec. 5.1: the boundary pressure force, Eq. 32 -> Eq. 34.
    correctBoundaryVolumeGradients(
        simulation_.fluidModelView(), correction_matrices.data(),
        mutable_neighborhood.boundary_volume_gradient_corrected);
  }
}

} // namespace hagelslag
