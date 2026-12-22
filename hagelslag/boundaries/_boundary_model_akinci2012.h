#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/boundaries/_boundary_no_slip.h"
#include "hagelslag/boundaries/_rigid_boundary_body.h"

namespace hagelslag {

struct AkinciBoundaryKinematicsView {
  const Real *local_sample_positions;
  const std::int32_t *sample_body_indices;
  const Real *body_positions;
  const Real *body_rotations;
  const Real *body_velocities;
  const Real *body_angular_velocities;
  std::int64_t sample_count;
  std::int64_t body_count;
};

void computeAkinciBoundaryVolumes(const Real *positions,
                                  std::int64_t particle_count,
                                  Real support_radius, bool simulation_2d,
                                  KernelMethod kernel_method, Real *volumes);

// Akinci's V = 1/sum_b W, grouped the way SPlisHSPlasH does it in
// Simulation::updateBoundaryVolume: every body that is neither dynamic nor
// animated shares one kernel sum, while each dynamic or animated body is
// summed over its own samples alone. A moving wall therefore never sees the
// static walls it abuts, and they never see it.
void computeGroupedAkinciBoundaryVolumes(
    const Real *positions, const std::int32_t *sample_body_indices,
    std::int64_t sample_count, const bool *body_dynamic,
    const bool *body_animated, std::int64_t body_count, Real support_radius,
    bool simulation_2d, KernelMethod kernel_method, Real *volumes);

class BoundaryModelAkinci2012 final : public BoundaryModel {
public:
  BoundaryModelAkinci2012(std::vector<RigidBoundaryBody> bodies,
                          Real support_radius, bool simulation_2d,
                          KernelMethod kernel_method);

  void update(FluidModel &fluid_model, Real *diagnostics) override;
  void addToFluidModelView(FluidModelView &view) override;
  void updateNoSlipVelocities(const FluidModelView &fluid) override;

  const Real *pointSetPositions() const override { return positions_.data(); }
  std::int64_t pointSetSize() const override { return particle_count_; }
  bool usesPointSetNeighborhoodSearch() const override { return true; }
  const Real *samplePositions() const override { return positions_.data(); }
  const Real *sampleVolumes() const override { return volumes_.data(); }
  std::int64_t sampleCount() const override { return particle_count_; }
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
  AkinciBoundaryKinematicsView kinematicsView() const {
    return {local_positions_.data(), particle_body_indices_.data(),
            body_positions_.data(),  body_rotations_.data(),
            body_velocities_.data(), body_angular_velocities_.data(),
            particle_count_,         body_count_};
  }

  int wallFaces(std::int64_t body, const Real *x, const Real *gradient,
                WallFace *faces) const override;
  void beginFluidStep() override;
  void accumulateFluidReaction() override;
  void addBodyVelocities(const Real *change, Real factor) override;
  void integrateRigidBodies(Real time_step_size, const Real *gravity,
                            Real contact_tolerance,
                            int maximum_contact_iterations,
                            Real *diagnostics) override;

private:
  void updateBoundaryParticles();
  void updateWorldInverseInertia();
  void clearReactionForces();
  void applyAccumulatedReactionForces(Real time_step_size, const Real *gravity);

  std::int64_t body_count_ = 0;
  std::int64_t particle_count_ = 0;
  bool has_dynamic_body_ = false;
  bool has_travelling_body_ = false;
  bool simulation_2d_ = false;
  std::vector<Real> local_positions_;
  std::vector<Real> positions_;
  std::vector<Real> velocities_;
  BoundaryNoSlipVelocities no_slip_velocities_;
  std::vector<Real> volumes_;
  Real pressure_weight_ = Real{1};
  Real support_radius_ = Real{0};
  std::vector<std::int32_t> particle_body_indices_;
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
  std::int64_t force_thread_count_ = 1;
  std::int64_t force_slot_size_ = 3;
  std::vector<Real> reaction_forces_;
  std::vector<Real> reaction_torques_;
  std::vector<Real> accumulated_forces_;
  std::vector<Real> accumulated_torques_;

  std::vector<Real> box_min_, box_max_, domain_min_, domain_max_, cell_size_;
  std::vector<Real> inverse_cell_size_, signed_distance_;
  std::vector<std::int32_t> resolution_, cell_offsets_{0}, cells_;
  std::vector<std::int32_t> node_offsets_{0}, closed_faces_;
  std::vector<std::int32_t> contact_geometry_kinds_;
  std::vector<Real> contact_local_points_, contact_weights_;
  std::vector<std::int32_t> contact_point_offsets_{0};
  std::vector<Real> pair_contact_local_points_, pair_contact_weights_;
  std::vector<std::int32_t> pair_contact_point_offsets_{0};
};

} // namespace hagelslag
