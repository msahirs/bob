#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/boundaries/_boundary_no_slip.h"
#include "hagelslag/boundaries/_rigid_boundary_model.h"

namespace hagelslag {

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

class BoundaryModelAkinci2012 final : public RigidBoundaryModel {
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

  Real maximumPointVelocitySquared() const override;
  BoundaryReplayView replayView() const override;
  int wallFaces(std::int64_t body, const Real *x, const Real *gradient,
                WallFace *faces) const override;
  void integrateRigidBodies(Real time_step_size, const Real *gravity,
                            Real contact_tolerance,
                            int maximum_contact_iterations,
                            Real *diagnostics) override;

private:
  void updateBoundaryParticles();

  std::int64_t particle_count_ = 0;
  std::vector<Real> local_positions_;
  std::vector<Real> positions_;
  std::vector<Real> velocities_;
  BoundaryNoSlipVelocities no_slip_velocities_;
  std::vector<Real> volumes_;
  Real pressure_weight_ = Real{1};
  Real support_radius_;
  std::vector<std::int32_t> particle_body_indices_;
};

} // namespace hagelslag
