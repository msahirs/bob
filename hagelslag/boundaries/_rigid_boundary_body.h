#pragma once

#include <array>
#include <vector>

#include "hagelslag/boundaries/_bender_boundary_map.h"

namespace hagelslag {

// Method-neutral native rigid-boundary description. A scene may select the
// Akinci particle samples or the Bender volume map; pose and inertial state
// remain authoritative and shared.
struct RigidBoundaryBody {
  BenderBoundaryMap bender_boundary_map;
  std::vector<Real> akinci_boundary_particles;
  std::array<Real, 3> position{};
  std::array<Real, 9> rotation{Real{1}, Real{0}, Real{0}, Real{0}, Real{1},
                               Real{0}, Real{0}, Real{0}, Real{1}};
  std::array<Real, 3> velocity{};
  std::array<Real, 3> angular_velocity{};
  bool dynamic = false;
  // SPlisHSPlasH RigidBodyObject::isAnimated: a body whose motion is
  // prescribed rather than solved for. StaticRigidBody::setVelocity is a no-op
  // unless this is set, so a moving wall must declare it. It also selects how
  // the Akinci volumes are grouped (Simulation::updateBoundaryVolume) and
  // whether the body bounds the CFL step.
  bool animated = false;
  Real inverse_mass = Real{0};
  std::array<Real, 9> local_inverse_inertia{};
  Real maximum_distance = Real{0};
};

} // namespace hagelslag
