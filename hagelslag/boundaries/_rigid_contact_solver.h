#pragma once

#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

// One dynamic rigid body's non-penetration contact against one static box
// container, solved as a coupled implicit interface complementarity problem.
//
// Each of the dynamic body's body-local surface samples is mapped to the
// container's local frame, where all six planar box inequalities define the
// exact end-step gap constraints. Each surface sample carries a non-negative normal
// pressure-impulse density enforcing the discrete non-penetration velocity
// required to eliminate penetration after this time step. Per
// iteration all
// samples are updated simultaneously and their quadrature-integrated impulse
// and torque are applied to the body. Momentum is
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
    const bool* closed_faces,        // [6] container face mask
    const Real* con_position,        // [3]
    const Real* con_rotation,        // [9] world-to-local (row major)
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics);

}  // namespace hagelslag
