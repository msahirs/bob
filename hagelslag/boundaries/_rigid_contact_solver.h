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

// One dynamic rigid body's non-penetration contact against one static box
// container, solved as a coupled implicit sequential-impulse contact LCP by
// projected Gauss-Seidel.
//
// Each of the dynamic body's body-local surface samples is mapped to the
// container's local frame, where the signed distance + outward normal against
// the axis-aligned container box give a penetrating contact wherever the signed
// distance <= 0. Each contact carries a non-negative accumulated normal impulse
// lambda_i (clamped >= 0) enforcing the discrete non-penetration velocity
// required to eliminate penetration after this time step. Per
// iteration all
// contacts' impulse increments are applied to the running body velocity
// (Gauss-Seidel), using each contact's exact effective mass. Momentum is
// conserved (the static container has infinite mass and absorbs the reaction).
//
// The solve is impulse/velocity only. Penetration receives the exact discrete
// target penetration / dt, with no Baumgarte gain,
// restitution, or position-based solve. The sweep repeats until the worst
// residual inward velocity
// drops below `tolerance` or `max_iterations` is reached; the body velocity /
// angular velocity are corrected in place.
//
// Buffers (all body-local for the surface samples, world for the container pose):
//   surface_local     [S,3]  dynamic-body-local surface sample points
//   dyn_position/rotation      dynamic body world pose (rotation row-major 3x3,
//                              world-to-local convention matching WorldToLocal)
//   box_min/box_max   [3]     container box half-extents in ITS local frame
//   con_position/rotation      container world pose
// The dynamic body's inverse mass / world inverse inertia are supplied directly.
// Returns the number of outer iterations run.
int SolveStaticBoxContacts(
    const Real* surface_local,       // [S,3]
    const Real* surface_weights,     // [S]
    int64_t sample_count,
    const Real* dyn_position,        // [3]
    const Real* dyn_rotation,        // [9] world-to-local (row major)
    Real dyn_inv_mass,
    const Real* dyn_world_inertia_inverse,  // [9]
    Real* dyn_velocity,              // [3] read-write
    Real* dyn_angular_velocity,      // [3] read-write
    const Real* box_min,             // [3] container local
    const Real* box_max,             // [3] container local
    const Real* con_position,        // [3]
    const Real* con_rotation,        // [9] world-to-local (row major)
    Real map_thickness,              // container boundary map thickness
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics);

}  // namespace hagelslag
