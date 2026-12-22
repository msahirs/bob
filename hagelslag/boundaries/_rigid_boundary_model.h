#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/boundaries/_rigid_boundary_body.h"

namespace hagelslag {

// Pose, inertia, fluid reaction and contact state of the rigid bodies behind a
// boundary. Both boundary methods share it; they differ only in how the fluid
// sees the surface.
class RigidBoundaryModel : public BoundaryModel {
public:
  std::int64_t bodyCount() const override { return body_count_; }
  const Real *bodyPositions() const override { return body_positions_.data(); }
  const Real *bodyRotations() const override { return body_rotations_.data(); }
  const Real *bodyVelocities() const override {
    return body_velocities_.data();
  }
  Real *mutableBodyVelocities() override { return body_velocities_.data(); }
  const Real *bodyAngularVelocities() const override {
    return body_angular_velocities_.data();
  }
  const bool *dynamicBodies() const override { return body_dynamic_.get(); }
  const Real *bodyMaximumDistances() const override {
    return body_maximum_distances_.data();
  }

  void beginFluidStep() override;
  void accumulateFluidReaction() override;
  void addBodyVelocities(const Real *change, Real factor) override;
  void integrateRigidBodies(Real time_step_size, const Real *gravity,
                            Real contact_tolerance,
                            int maximum_contact_iterations,
                            Real *diagnostics) override;

protected:
  RigidBoundaryModel(const std::vector<RigidBoundaryBody> &bodies,
                     bool simulation_2d);

  void addBodiesToFluidModelView(FluidModelView &view);
  void addBodiesToReplayView(BoundaryReplayView &view) const;

  std::int64_t body_count_;
  bool has_dynamic_body_ = false;
  bool has_travelling_body_ = false;
  bool simulation_2d_;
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

  // Contact geometry, concatenated over the bodies.
  std::vector<Real> box_min_;
  std::vector<Real> box_max_;
  std::vector<Real> domain_min_;
  std::vector<Real> domain_max_;
  std::vector<std::int32_t> resolution_;
  std::vector<Real> cell_size_;
  std::vector<Real> inverse_cell_size_;
  std::vector<std::int32_t> cell_offsets_{0};
  std::vector<std::int32_t> cells_;
  std::vector<std::int32_t> node_offsets_{0};
  std::vector<Real> signed_distance_;
  std::vector<std::int32_t> closed_faces_;
  std::vector<std::int32_t> contact_geometry_kinds_;
  std::vector<Real> contact_local_points_;
  std::vector<Real> contact_weights_;
  std::vector<std::int32_t> contact_point_offsets_{0};
  std::vector<Real> pair_contact_local_points_;
  std::vector<Real> pair_contact_weights_;
  std::vector<std::int32_t> pair_contact_point_offsets_{0};

private:
  void allocateReactionBuffers();
  void clearReactionForces();
  void applyAccumulatedReactionForces(Real time_step_size, const Real *gravity);
  void updateWorldInverseInertia();
};

} // namespace hagelslag
