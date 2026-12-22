#pragma once

#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_time_step.h"
#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

class DFSPHStepRecord;

struct DFSPHProjectionParameters {
  std::int64_t maximum_iterations = 100;
  std::int64_t minimum_iterations = 1;
  Real maximum_error_percent = Real{0.1};
  Real relaxation = Real{0.5};
  bool warmstart = true;
  // A free surface makes incompressibility a unilateral (Signorini) condition:
  // the fluid resists compression but nothing holds it together in tension, so
  // the multiplier is clamped to p >= 0 and only compression counts toward the
  // solve's error. That is what SPlisHSPlasH does (TimeStepDFSPH.cpp:606, 692)
  // and it is right for every scene it ships, all of which have a free surface.
  //
  // A closed, fully submerged domain has no free surface and the constraint is
  // two-sided: rho = rho0 everywhere, with the pressure determined up to a
  // constant by a pure-Neumann problem and free to go negative. Clamping there
  // does not merely lose accuracy, it forbids the solution -- the lid-driven
  // cavity's Stokes corner flow is singular with negative pressure at the
  // upstream top corner, so under the clamp that corner has nothing holding it
  // and voids out. Only the gradient of p enters the dynamics, so the
  // undetermined constant is harmless.
  bool free_surface = true;
};

struct DFSPHParameters {
  std::int64_t maximum_pressure_iterations = 100;
  std::int64_t minimum_pressure_iterations = 2;
  Real maximum_density_error_percent = Real{0.01};
  std::int64_t maximum_divergence_iterations = 100;
  std::int64_t minimum_divergence_iterations = 1;
  Real maximum_divergence_error_percent = Real{0.1};
  Real relaxation = Real{0.5};
  bool pressure_warmstart = true;
  bool divergence_warmstart = true;
  // See DFSPHProjectionParameters::free_surface.
  bool free_surface = true;
  // Selects the scheme of _time_step_divergence_free.cpp. It reads the
  // tolerances and iteration limits above ("divergence" for the velocity
  // projection, "density"/"pressure" for the position correction); relaxation
  // does not apply.
  bool divergence_free_scheme = false;
  // Weight of the new half step in the projected velocity of that scheme when
  // there is no free surface; 1/2 is energy conserving.
  Real projection_theta = Real{0.6};
};

// One particle's DFSPH factor. Exposed so the standalone pass below and the
// fused density+factor traversal in solvers/sph/_time_step.cpp run the same
// arithmetic rather than two copies of it that could drift apart.
void computeDFSPHFactorForParticle(const FluidModelView &fluid,
                                   std::int64_t particle, Real *factors);

void computeDFSPHFactor(const FluidModelView &fluid, Real *factors);
void computeDFSPHFactorReplay(const FluidModelView &fluid, Real *factors);

class TimeStepDFSPH final : public TimeStep {
public:
  TimeStepDFSPH(Simulation &simulation, const DFSPHParameters &parameters);
  void initialize() override;
  void step() override;
  std::unique_ptr<StepRecord> recordStep() override;

  SimulationDataDFSPH &simulationData() { return simulation_data_; }

  // Pressure of the last step in pascals, one value per particle.
  Real *physicalPressure();

  // Accumulated worst-case particle displacement since the last spatial
  // sort; see NeighborhoodSearch::sort.
  Real motion_since_sort_ = Real{0};

  const SimulationDataDFSPH &simulationData() const { return simulation_data_; }

  static void divergenceSolve(const FluidModelView &fluid,
                              const SimulationDataDFSPHView &simulation_data,
                              Real time_step_size,
                              const DFSPHProjectionParameters &parameters,
                              const Real *neighbor_counts, Real *velocities,
                              Real *divergence_multipliers, Real *diagnostics);

  static void pressureSolve(const FluidModelView &fluid,
                            const SimulationDataDFSPHView &simulation_data,
                            Real time_step_size,
                            const DFSPHProjectionParameters &parameters,
                            Real *velocities, Real *pressure_multipliers,
                            Real *diagnostics);

  // Replays the continuous DFSPH projection with an already-recorded number
  // of Jacobi iterations. Neighbor topology and stopping decisions are
  // discrete; fixed-count replay keeps both outside reverse-mode AD while
  // using the exact same per-particle update equations as the adaptive solve.
  static void divergenceSolveDifferentiableReplay(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, const Real *neighbor_counts,
      std::int64_t iteration_count, Real *velocities,
      Real *divergence_multipliers);

  static void pressureSolveDifferentiableReplay(
      const FluidModelView &fluid,
      const SimulationDataDFSPHView &simulation_data, Real time_step_size,
      const DFSPHProjectionParameters &parameters, std::int64_t iteration_count,
      Real *velocities, Real *pressure_multipliers);

private:
  bool sortParticles();
  void updateDensityAndFactor();
  void stepDivergenceFree();
  bool usesWallFaces() const;
  // 2 |g| H over the fluid's height H: the square of the Torricelli speed. A
  // fluid at rest under a deep column needs a small step although nothing
  // moves yet, because particle arrangements under pressure react at
  // sqrt(p / rho); the CFL condition has to resolve that. Zero without
  // gravity. It is taken from the column height, not from the solved pressure:
  // the density solve's multiplier contains a drift correction growing as
  // 1/dt^2, which would feed back into ever smaller steps.
  Real gravitySpeedSquared() const;

  DFSPHParameters parameters_;
  SimulationDataDFSPH simulation_data_;
  DFSPHStepRecord *active_step_record_ = nullptr;
  // The dfsph scheme stores its multipliers scaled by powers of this step.
  Real last_time_step_size_ = Real{0};
};

} // namespace hagelslag
