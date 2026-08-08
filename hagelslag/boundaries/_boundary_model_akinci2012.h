#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hagelslag/boundaries/_boundary_model.h"

namespace hagelslag {

void computeAkinciBoundaryVolumes(const Real *positions,
                                  std::int64_t particle_count,
                                  Real support_radius, bool simulation_2d,
                                  Real *volumes);

class BoundaryModelAkinci2012 final : public BoundaryModel {
public:
  BoundaryModelAkinci2012(const Real *positions, const Real *volumes,
                          std::int64_t particle_count);

  void update(FluidModel &fluid_model, Real *diagnostics) override;
  void addToFluidModelView(FluidModelView &view) override;

  const Real *pointSetPositions() const override { return positions_.data(); }
  std::int64_t pointSetSize() const override { return particle_count_; }
  bool usesPointSetNeighborhoodSearch() const override { return true; }
  const Real *samplePositions() const override { return positions_.data(); }
  const Real *sampleVolumes() const override { return volumes_.data(); }
  std::int64_t sampleCount() const override { return particle_count_; }
  std::int64_t bodyCount() const override { return 1; }

  const Real *bodyPositions() const override { return body_position_; }
  const Real *bodyRotations() const override { return body_rotation_; }
  const Real *bodyVelocities() const override { return body_velocity_; }
  const Real *bodyAngularVelocities() const override {
    return body_angular_velocity_;
  }
  const bool *dynamicBodies() const override { return body_dynamic_.get(); }
  const Real *bodyMaximumDistances() const override {
    return body_maximum_distance_;
  }

private:
  std::vector<Real> positions_;
  std::vector<Real> velocities_;
  std::vector<Real> volumes_;
  std::int64_t particle_count_;
  Real body_position_[3] = {Real{0}, Real{0}, Real{0}};
  Real body_rotation_[9] = {Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                            Real{0}, Real{0}, Real{0}, Real{1}};
  Real body_velocity_[3] = {Real{0}, Real{0}, Real{0}};
  Real body_angular_velocity_[3] = {Real{0}, Real{0}, Real{0}};
  std::unique_ptr<bool[]> body_dynamic_;
  Real body_maximum_distance_[1] = {Real{0}};
};

} // namespace hagelslag
