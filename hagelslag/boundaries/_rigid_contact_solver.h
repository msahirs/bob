#pragma once

#include <cstdint>

#include "hagelslag/search/_ffi_common.h"
#include "hagelslag/solvers/dfsph/_fluid_model.h"

namespace hagelslag {

// Per-body rigid kinematics + mass properties for the contact solvers. Bodies
// are laid out [B, .] body-major, matching the JAX-side stack_kinematics carry
// arrays. Body 0 is the static container; bodies 1.. are dynamic. velocity /
// angular_velocity are read-modify-write (the solvers correct them in place);
// everything else is read-only for the duration of a solve.
struct RigidBodyContactView {
  Real* velocity = nullptr;               // [B,3] read-write
  Real* angular_velocity = nullptr;       // [B,3] read-write
  const Real* position = nullptr;         // [B,3] centre of mass
  const Real* inv_mass = nullptr;         // [B]   0 for static bodies
  const Real* world_inertia_inverse = nullptr;  // [B,3,3] world-frame I^{-1}
  const bool* dynamic = nullptr;          // [B]
  int64_t body_count = 0;
};

// Gauss-Seidel tangential no-slip impulse solve between fluid particles and the
// dynamic Bender rigid bodies, mirroring the (deleted) JAX
// apply_bender_no_slip_constraints. For each dynamic body b and each of its
// fluid contacts i (slot = b*boundary_count + i, valid where
// fluid.boundary_volumes[slot] > 0), a 2x2 tangential impulse is solved that
// zeroes the tangential relative velocity between the fluid particle and the
// rigid body's point velocity at the contact, and applied to BOTH the fluid
// particle velocity (velocities_out, in place, momentum-conserving) and the
// rigid body velocity/angular velocity (bodies, in place). The full body sweep
// repeats until the worst-case tangential contact speed drops below `tolerance`
// or `max_iterations` outer iterations are reached. Returns the number of outer
// iterations actually run.
int SolveNoSlipContacts(
    const FluidModelView& fluid,
    RigidBodyContactView& bodies,
    Real* velocities_out,
    Real fluid_inv_mass,
    Real tolerance,
    int max_iterations,
    Real* diagnostics);

}  // namespace hagelslag
