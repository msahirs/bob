#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

class BoundaryModel {
public:
  virtual ~BoundaryModel() = default;
  BoundaryModel(const BoundaryModel &) = delete;
  BoundaryModel &operator=(const BoundaryModel &) = delete;

  virtual void update(FluidModel &fluid_model, Real *diagnostics) = 0;
  virtual void addToFluidModelView(FluidModelView &view) = 0;

  virtual const Real *pointSetPositions() const = 0;
  virtual std::int64_t pointSetSize() const = 0;
  virtual bool usesPointSetNeighborhoodSearch() const = 0;
  virtual const Real *samplePositions() const = 0;
  virtual const Real *sampleVolumes() const = 0;
  virtual std::int64_t sampleCount() const = 0;
  virtual std::int64_t bodyCount() const = 0;

  virtual const Real *bodyPositions() const = 0;
  virtual const Real *bodyRotations() const = 0;
  virtual const Real *bodyVelocities() const = 0;
  virtual const Real *bodyAngularVelocities() const = 0;
  virtual const bool *dynamicBodies() const = 0;
  virtual const Real *bodyMaximumDistances() const = 0;

  // Dynamic-boundary stages are part of the shared simulation contract. A
  // static boundary has no reaction or pose state, so these operations are
  // intentionally empty there.
  virtual void consumeDivergenceReaction(Real /*time_step_size*/) {}
  virtual void beginNonPressureForces() {}
  virtual void consumeNonPressureReactionAndGravity(Real /*time_step_size*/,
                                                    const Real * /*gravity*/) {}
  virtual void updateContactPointVelocities() {}
  virtual void consumePressureReaction(Real /*time_step_size*/) {}
  virtual void integrateRigidBodies(Real /*time_step_size*/,
                                    Real /*contact_tolerance*/,
                                    int /*maximum_contact_iterations*/,
                                    Real * /*diagnostics*/) {}

protected:
  BoundaryModel() = default;
};

} // namespace hagelslag
