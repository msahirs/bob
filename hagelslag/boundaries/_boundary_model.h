#pragma once

#include <cstdint>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

// Non-owning boundary state needed to replay a differentiable fluid step.
// Representation-specific storage is exposed by the boundary module, so a
// solver record never downcasts to a concrete boundary implementation.
struct BoundaryReplayView {
  BoundaryRepresentation representation =
      BoundaryRepresentation::ParticleSamples;
  std::int64_t body_count = 0;
  std::int64_t sample_count = 0;
  const Real *local_sample_positions = nullptr;
  const Real *body_positions = nullptr;
  const Real *body_rotations = nullptr;
  const Real *body_velocities = nullptr;
  const Real *body_angular_velocities = nullptr;
  const Real *box_min = nullptr;
  const Real *box_max = nullptr;
  const Real *map_domain_min = nullptr;
  const Real *map_domain_max = nullptr;
  const std::int32_t *map_resolution = nullptr;
  const Real *map_cell_size = nullptr;
  const Real *map_inverse_cell_size = nullptr;
  const std::int32_t *map_cell_offsets = nullptr;
  const std::int32_t *map_cells = nullptr;
  const std::int32_t *map_node_offsets = nullptr;
  const Real *signed_distance_nodes = nullptr;
  const Real *volume_nodes = nullptr;
  const Real *map_support_radius = nullptr;
  const Real *map_particle_radius = nullptr;
  const Real *map_thickness = nullptr;
  const std::int32_t *map_solid_inside = nullptr;
  const std::int32_t *map_closed_faces = nullptr;
  const std::int32_t *map_contact_geometry_kinds = nullptr;
};

class BoundaryModel {
public:
  virtual ~BoundaryModel() = default;
  BoundaryModel(const BoundaryModel &) = delete;
  BoundaryModel &operator=(const BoundaryModel &) = delete;

  virtual void update(FluidModel &fluid_model, Real *diagnostics) = 0;
  virtual void addToFluidModelView(FluidModelView &view) = 0;

  // Refreshes the mirrored wall velocities that hold no-slip in the viscous
  // stencil (Adami et al. 2012). Called once per step after the neighbour
  // search and before the non-pressure forces, since the mirror depends on
  // the current fluid velocities. A representation with no wall samples to
  // mirror -- a volume map -- has nothing to do here.
  virtual void updateNoSlipVelocities(const FluidModelView & /*fluid*/) {}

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
  // Prescribed wall motion is set from outside the solver (an animated lid,
  // a scripted body), and the rest-state relaxation has to hold it at zero
  // while it settles, so the velocities are writable.
  virtual Real *mutableBodyVelocities() = 0;
  virtual const Real *bodyAngularVelocities() const = 0;
  virtual const bool *dynamicBodies() const = 0;
  virtual const Real *bodyMaximumDistances() const = 0;
  virtual Real maximumPointVelocitySquared() const = 0;
  virtual BoundaryReplayView replayView() const = 0;

  // Dynamic-boundary stages are part of the shared simulation contract. A
  // static boundary has no reaction or pose state, so these operations are
  // intentionally empty there.
  virtual void beginFluidStep() {}
  virtual void accumulateFluidReaction() {}
  // Adds factor * change to the velocities of all bodies, [bodies, 6] linear
  // and angular.
  virtual void addBodyVelocities(const Real * /*change*/, Real /*factor*/) {}
  // Keeps particles from crossing walls whose geometry is known exactly.
  virtual void limitWallApproach(const FluidModelView & /*fluid*/,
                                 Real /*time_step_size*/,
                                 Real * /*velocities*/) {}
  // Splits a volume-map contact into the flat faces it consists of, given the
  // contact's grad(lambda) at x. Fills everything but the velocities and
  // returns the number of faces, or 0 to keep it as one face along the
  // gradient.
  virtual int wallFaces(std::int64_t /*body*/, const Real * /*x*/,
                        const Real * /*gradient*/,
                        WallFace * /*faces*/) const {
    return 0;
  }
  virtual void integrateRigidBodies(Real /*time_step_size*/,
                                    const Real * /*gravity*/,
                                    Real /*contact_tolerance*/,
                                    int /*maximum_contact_iterations*/,
                                    Real * /*diagnostics*/) {}

protected:
  BoundaryModel() = default;
};

} // namespace hagelslag
