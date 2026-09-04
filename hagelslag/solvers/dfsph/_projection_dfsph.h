#pragma once

#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag::dfsph_detail {

void computeDensityChange(const FluidModelView &fluid, const Real *velocities,
                          Real *density_change);
Real computeDensityChangeForParticle(const FluidModelView &fluid,
                                     const Real *velocities,
                                     std::int64_t particle);
void computeDensityChangeReplay(const FluidModelView &fluid,
                                const Real *velocities, Real *density_change);
Real computePressureOperator(const FluidModelView &fluid,
                             const Real *acceleration,
                             std::int64_t particle);
void computeProjectionAccelerationForParticle(const FluidModelView &fluid,
                                              const Real *pressure,
                                              Real *pressure_acceleration,
                                              std::int64_t particle);
void prepareProjectionIterationReplay(const FluidModelView &fluid,
                                      const Real *pressure,
                                      Real *pressure_acceleration);
void finishProjectionSolve(const FluidModelView &fluid,
                           const SimulationDataDFSPHView &simulation_data,
                           Real time_step_size, Real multiplier_scale,
                           Real *velocities, Real *pressure);
void finishProjectionSolveReplay(const FluidModelView &fluid,
                                 const SimulationDataDFSPHView &simulation_data,
                                 Real time_step_size, Real multiplier_scale,
                                 Real *velocities, Real *pressure);

} // namespace hagelslag::dfsph_detail
