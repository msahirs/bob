#pragma once

#include <cstdint>

#include "hagelslag/solvers/sph/_types.h"

namespace hagelslag {

// Frictionless non-penetration for rigid-body contact rows. Every row carries
// body indices, a world contact point and normal, a gap and a sample weight;
// rows with a non-positive weight are skipped.
//
// The velocities are projected onto gap_i + dt J_i v >= 0 in the kinetic-energy
// norm. Its dual LCP is solved exactly by an active-set method, one connected
// component of the body-contact graph at a time and components in parallel.
// The solve is impulse/velocity only: penetration receives the target
// penetration / dt, with no Baumgarte gain, restitution or position solve.
// `tolerance` is the tolerance on the gap and on the complementarity residual,
// `max_iterations` bounds the constraints activated per component.
//
// Returns the largest number of iterations any component took.
int solveRigidContactsBatched(
    const Real *contact_points,    // [C,3] world
    const Real *contact_normals,   // [C,3], points from body B toward body A
    const Real *contact_gaps,      // [C]
    const Real *contact_weights,   // [C]
    const Real *contact_angular_a, // [C,3], null uses point lever arm
    const Real *contact_angular_b, // [C,3], null uses point lever arm
    const int32_t *contact_body_a, // [C]
    const int32_t *contact_body_b, // [C], -1 for static world
    int64_t contact_count, int64_t body_count,
    const Real *dyn_position,              // [B,3]
    const Real *dyn_inv_mass,              // [B]
    const Real *dyn_world_inertia_inverse, // [B,3,3]
    Real *dyn_velocity,                    // [B,3] read-write
    Real *dyn_angular_velocity,            // [B,3] read-write
    Real dt, Real tolerance, int max_iterations, Real *diagnostics);

} // namespace hagelslag
