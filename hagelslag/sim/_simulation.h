#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/forces/viscosity/_viscosity_state.h"
#include "hagelslag/forces/vorticity/_vorticity_state.h"
#include "hagelslag/search/_neighborhood_search.h"
#include "hagelslag/sim/_step_record.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_time_step.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

class Simulation final {
public:
  Simulation(const Real *positions, const Real *velocities, const Real *volumes,
             std::int64_t particle_count,
             std::unique_ptr<BoundaryModel> boundary_model,
             const SimulationParameters &parameters,
             Real initial_time_step_size, bool simulation_2d);

  Simulation(std::vector<Real> positions, std::vector<Real> velocities,
             std::vector<Real> volumes,
             std::unique_ptr<BoundaryModel> boundary_model,
             const SimulationParameters &parameters,
             Real initial_time_step_size, bool simulation_2d);

  void setTimeStep(std::unique_ptr<TimeStep> time_step);
  void step();
  // Re-runs the neighbour search and rebuilds densities and DFSPH factors
  // without advancing the simulation. Needed to evaluate the density estimator
  // after changing particle volumes, which is how the rest-density calibration
  // avoids borrowing step() and polluting the solver's warm-start state.
  void refreshDensities();
  std::unique_ptr<StepRecord> recordStep();
  TimeStep &timeStep() { return *time_step_; }
  const TimeStep &timeStep() const { return *time_step_; }

  FluidModel &fluidModel() { return fluid_model_; }
  const FluidModel &fluidModel() const { return fluid_model_; }
  NeighborhoodSearch &neighborhoodSearch() { return neighborhood_search_; }
  const SimulationParameters &parameters() const { return parameters_; }
  SimulationParameters &parameters() { return parameters_; }
  bool is2D() const { return simulation_2d_; }
  Real timeStepSize() const { return time_step_size_; }
  void setTimeStepSize(Real value) { time_step_size_ = value; }
  std::int64_t stepIndex() const { return step_index_; }

  BoundaryModel &boundaryModel() { return *boundary_model_; }
  const BoundaryModel &boundaryModel() const { return *boundary_model_; }
  std::int64_t boundaryBodyCount() const {
    return boundary_model_->bodyCount();
  }
  ViscosityState &viscosityState() { return viscosity_state_; }
  const ViscosityState &viscosityState() const { return viscosity_state_; }
  VorticityState &vorticityState() { return vorticity_state_; }
  const VorticityState &vorticityState() const { return vorticity_state_; }
  std::vector<Real> &kernelGradients() { return kernel_gradients_; }
  // One V_j * g(q) per fluid edge; see NeighborhoodData::
  // fluid_volume_gradient_scale.
  std::vector<Real> &kernelGradientScales() { return kernel_gradient_scales_; }

  // Backing storage for the opt-in RKPM gradient-correction matrices (one 3x3
  // per particle). Resized by the caller when
  // parameters().gradient_correction_enabled is set; empty otherwise, so the
  // allocation and the per-step computation both disappear when the feature
  // is off.
  std::vector<Real> &gradientCorrectionMatrices() {
    return gradient_correction_matrices_;
  }

  // Recomputes the wall faces for the current positions; fluidModelView() then
  // carries them.
  void updateWallFaces();

  FluidModelView fluidModelView() const;

private:
  FluidModel fluid_model_;
  NeighborhoodSearch neighborhood_search_;
  SimulationParameters parameters_;
  std::unique_ptr<BoundaryModel> boundary_model_;
  bool simulation_2d_;
  Real time_step_size_;
  std::int64_t step_index_ = 0;
  std::unique_ptr<TimeStep> time_step_;
  ViscosityState viscosity_state_;
  VorticityState vorticity_state_;
  std::vector<Real> kernel_gradients_;
  std::vector<Real> kernel_gradient_scales_;
  std::vector<Real> gradient_correction_matrices_;
  WallFaceList wall_faces_;
  bool has_wall_faces_ = false;
};

} // namespace hagelslag
