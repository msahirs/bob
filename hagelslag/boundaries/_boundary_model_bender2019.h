#pragma once

#include <cstdint>
#include <vector>

#include "hagelslag/boundaries/_bender_boundary.h"
#include "hagelslag/boundaries/_rigid_boundary_model.h"

namespace hagelslag {

class BoundaryModelBender2019 final : public RigidBoundaryModel {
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

  Real maximumPointVelocitySquared() const override;
  BoundaryReplayView replayView() const override;

  int wallFaces(std::int64_t body, const Real *x, const Real *gradient,
                WallFace *faces) const override;
  void limitWallApproach(const FluidModelView &fluid, Real time_step_size,
                         Real *velocities) override;

  BenderBoundaryBatchView boundaryBatchView() const;

private:
  std::int64_t fluid_particle_count_;
  std::vector<Real> boundary_volume_map_;
  std::vector<Real> support_radii_;
  std::vector<Real> particle_radii_;
  std::vector<Real> thicknesses_;
  std::vector<std::int32_t> solid_inside_;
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
