#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/boundaries/_bender_boundary_map.h"
#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/boundaries/_rigid_boundary_body.h"

namespace hagelslag {

class BoundaryModelBender2019 final : public BoundaryModel {
public:
  BoundaryModelBender2019(std::vector<RigidBoundaryBody> bodies,
                          std::int64_t fluid_particle_count,
                          bool simulation_2d);

  void update(FluidModel &fluid_model, Real *diagnostics) override;
  void addToFluidModelView(FluidModelView &view) override;

  const Real *pointSetPositions() const override { return nullptr; }
  std::int64_t pointSetSize() const override { return 0; }
  bool usesPointSetNeighborhoodSearch() const override { return false; }
  // A volume map has no sample sheet, but it does resolve one contact point
  // and volume per (body, fluid particle). Exposing that as the sample view
  // makes the coupling inspectable the same way Akinci's is, laid out
  // body-major: slot = body * fluid_particle_count + particle.
  const Real *samplePositions() const override {
    return boundary_positions_.data();
  }
  const Real *sampleVolumes() const override {
    return boundary_volumes_.data();
  }
  std::int64_t sampleCount() const override {
    return body_count_ * fluid_particle_count_;
  }
  std::int64_t bodyCount() const override { return body_count_; }

  const Real *bodyPositions() const override { return body_positions_.data(); }
  const Real *bodyRotations() const override { return body_rotations_.data(); }
  const Real *bodyVelocities() const override {
    return body_velocities_.data();
  }
  Real *mutableBodyVelocities() override {
    return body_velocities_.data();
  }
  const Real *bodyAngularVelocities() const override {
    return body_angular_velocities_.data();
  }
  const bool *dynamicBodies() const override { return body_dynamic_.get(); }
  const Real *bodyMaximumDistances() const override {
    return body_maximum_distances_.data();
  }
  Real maximumPointVelocitySquared() const override;
  BoundaryReplayView replayView() const override;

  void beginFluidStep() override;
  void accumulateFluidReaction() override;
  void addBodyVelocities(const Real *change, Real factor) override;
  int wallFaces(std::int64_t body, const Real *x, const Real *gradient,
                WallFace *faces) const override;
  void limitWallApproach(const FluidModelView &fluid, Real time_step_size,
                         Real *velocities) override;
  void integrateRigidBodies(Real time_step_size, const Real *gravity,
                            Real contact_tolerance,
                            int maximum_contact_iterations,
                            Real *diagnostics) override;

  BenderBoundaryBatchView boundaryBatchView() const;

private:
  void applyAccumulatedReactionForces(Real time_step_size, const Real *gravity);
  void clearReactionForces();
  void updateWorldInverseInertia();

  std::int64_t body_count_;
  std::int64_t fluid_particle_count_;
  bool has_dynamic_body_ = false;
  bool has_travelling_body_ = false;
  bool simulation_2d_ = false;
  std::vector<Real> body_positions_;
  std::vector<Real> body_rotations_;
  std::vector<Real> body_velocities_;
  std::vector<Real> body_angular_velocities_;
  std::unique_ptr<bool[]> body_dynamic_;
  std::unique_ptr<bool[]> body_animated_;
  std::unique_ptr<bool[]> body_travels_;
  std::unique_ptr<bool[]> body_held_;
  std::vector<Real> body_inverse_masses_;
  std::vector<Real> body_local_inverse_inertia_;
  std::vector<Real> body_world_inverse_inertia_;
  std::vector<Real> body_maximum_distances_;
  std::int64_t force_thread_count_;
  std::int64_t force_slot_size_;
  std::vector<Real> reaction_forces_;
  std::vector<Real> reaction_torques_;
  std::vector<Real> accumulated_forces_;
  std::vector<Real> accumulated_torques_;
  std::vector<Real> box_min_;
  std::vector<Real> box_max_;
  std::vector<Real> domain_min_;
  std::vector<Real> domain_max_;
  std::vector<std::int32_t> resolution_;
  std::vector<Real> cell_size_;
  std::vector<Real> inverse_cell_size_;
  std::vector<std::int32_t> cell_offsets_;
  std::vector<std::int32_t> cells_;
  std::vector<std::int32_t> node_offsets_;
  std::vector<Real> signed_distance_;
  std::vector<Real> boundary_volume_map_;
  std::vector<Real> support_radii_;
  std::vector<Real> particle_radii_;
  std::vector<Real> thicknesses_;
  std::vector<std::int32_t> solid_inside_;
  std::vector<std::int32_t> closed_faces_;
  std::vector<std::int32_t> contact_geometry_kinds_;
  std::vector<Real> contact_local_points_;
  std::vector<Real> contact_weights_;
  std::vector<std::int32_t> contact_point_offsets_;
  std::vector<Real> pair_contact_local_points_;
  std::vector<Real> pair_contact_weights_;
  std::vector<std::int32_t> pair_contact_point_offsets_;
  std::vector<Real> boundary_positions_;
  std::vector<Real> boundary_volumes_;
  std::vector<Real> boundary_velocities_;
  // Distance from each fluid particle to the body's surface. The contact
  // point is pushed deeper than this for pressure stability; the viscous
  // tangential samples belong on the surface (Bender et al. 2020 Fig. 5).
  std::vector<Real> boundary_surface_distances_;
  std::vector<Real> updated_fluid_positions_;
  std::vector<Real> updated_fluid_velocities_;
};

} // namespace hagelslag
