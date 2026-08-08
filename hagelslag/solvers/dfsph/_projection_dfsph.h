#pragma once

#include "hagelslag/solvers/dfsph/_simulation_data_dfsph.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag::dfsph_detail {

void computeDensityChange(const FluidModelView &fluid, const Real *velocities,
                          Real *density_change);
void computeDensityChangeSerial(const FluidModelView &fluid,
                                const Real *velocities, Real *density_change);
Real computePressureOperator(const FluidModelView &fluid,
                             const Real *acceleration,
                             const Real *body_linear_acceleration,
                             const Real *body_angular_acceleration,
                             std::int64_t particle);
bool prepareProjectionIteration(const FluidModelView &fluid,
                                const SimulationDataDFSPHView &simulation_data,
                                const Real *pressure,
                                Real *pressure_acceleration);
bool prepareProjectionIterationSerial(
    const FluidModelView &fluid, const SimulationDataDFSPHView &simulation_data,
    const Real *pressure);
void finishProjectionSolve(const FluidModelView &fluid,
                           const SimulationDataDFSPHView &simulation_data,
                           Real time_step_size, Real multiplier_scale,
                           Real *velocities, Real *pressure);
void finishProjectionSolveSerial(const FluidModelView &fluid,
                                 const SimulationDataDFSPHView &simulation_data,
                                 Real time_step_size, Real multiplier_scale,
                                 Real *velocities, Real *pressure);
void copyVectorFieldSerial(const Real *source, Real *destination,
                           std::int64_t particle_count);

} // namespace hagelslag::dfsph_detail
