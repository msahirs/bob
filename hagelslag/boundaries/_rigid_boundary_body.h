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
  // Volume of every Akinci sample of this body. 0 estimates it from the
  // sample spacing, V_b = 1 / sum_b' W_bb' (Akinci et al. 2012), which is for
  // a single sheet on a surface; samples that fill a lattice behind a wall
  // own their lattice cell instead.
  Real akinci_sample_volume = Real{0};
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
  // Whether an animated body moves with its velocity, like a gate being pulled
  // up. A lid that slides along itself stays where it is.
  bool travels = false;
  Real inverse_mass = Real{0};
  std::array<Real, 9> local_inverse_inertia{};
  Real maximum_distance = Real{0};
};

} // namespace hagelslag
