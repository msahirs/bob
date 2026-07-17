#pragma once

#include <cstdint>

#include "hagelslag/search/_ffi_common.h"

namespace hagelslag {

// Batched non-penetration for arbitrary rigid-body contact rows. Every row
// carries body indices, a world contact point/normal, gap, and surface area.
// Rows belonging to disconnected body-contact components are independent and
// are solved concurrently.  A connected component is a block LCP: its contact
// impulses are updated in Gauss--Seidel order, with every update applied to
// the bodies immediately.  This is the standard projected block
// Gauss--Seidel realization of the rigid-contact LCP.
//
// The solve is impulse/velocity only. Penetration receives the exact discrete
// target penetration / dt, with no Baumgarte gain, restitution, or
// position-based solve.  `tolerance` is the discrete contact and
// complementarity-residual tolerance.  Each contact-manifold block itself is
// solved by an exact active-set LCP update before the coupled outer residual is
// evaluated.
//
// Returns the number of outer iterations run.
int SolveRigidContactsBatched(
    const Real* contact_points,      // [C,3] world
    const Real* contact_normals,     // [C,3], points from body B toward body A
    const Real* contact_gaps,        // [C]
    const Real* contact_weights,     // [C]
    const Real* contact_angular_a,   // [C,3], null uses point lever arm
    const Real* contact_angular_b,   // [C,3], null uses point lever arm
    const int32_t* contact_body_a,   // [C]
    const int32_t* contact_body_b,   // [C], -1 for static world
    int64_t contact_count,
    int64_t body_count,
    const Real* dyn_position,        // [B,3]
    const Real* dyn_rotation,        // [B,3,3]
    const Real* dyn_inv_mass,        // [B]
    const Real* dyn_world_inertia_inverse,  // [B,3,3]
    Real* dyn_velocity,              // [B,3] read-write
    Real* dyn_angular_velocity,      // [B,3] read-write
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics);

}  // namespace hagelslag
