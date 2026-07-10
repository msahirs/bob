#include "hagelslag/boundaries/_rigid_contact_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/solvers/dfsph/_neighbor_iteration.h"

namespace hagelslag {
namespace {

inline Real Dot3(const Real* a, const Real* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline void Cross3(const Real* a, const Real* b, Real* out) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

// out = M (3x3, row-major) * v.
inline void Mat3Vec(const Real* m, const Real* v, Real* out) {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

// Two orthonormal tangents spanning the plane perpendicular to unit `normal`,
// mirroring the deleted _orthogonal_vectors: pick a reference axis not nearly
// parallel to the normal, t1 = normalize(normal x ref), t2 = normal x t1.
inline void OrthogonalVectors(const Real* normal, Real* t1, Real* t2) {
  Real ref[3];
  if (std::abs(normal[0]) < Real{0.9}) {
    ref[0] = Real{1}; ref[1] = Real{0}; ref[2] = Real{0};
  } else {
    ref[0] = Real{0}; ref[1] = Real{1}; ref[2] = Real{0};
  }
  Cross3(normal, ref, t1);
  const Real len = std::sqrt(Dot3(t1, t1));
  const Real inv = Real{1} / std::max(len, Real{1.0e-12});
  t1[0] *= inv; t1[1] *= inv; t1[2] *= inv;
  Cross3(normal, t1, t2);
}

// Change in the fluid<->rigid *relative* velocity at the contact per unit
// impulse applied along `dir` to the fluid particle (and -dir to the rigid
// body), mirroring _relative_velocity_delta_from_fluid_impulse. `rel` is the
// contact point measured from the rigid body centre of mass; `wI` is the
// body's world-frame inverse inertia (symmetric).
inline void RelativeVelocityDelta(
    const Real* rel, const Real* dir, Real fluid_inv_mass, Real rigid_inv_mass,
    const Real* wI, Real* out) {
  // rigid_impulse = -dir
  Real rigid_impulse[3] = {-dir[0], -dir[1], -dir[2]};
  Real torque[3];
  Cross3(rel, rigid_impulse, torque);          // r x J
  Real angular_delta[3];
  Mat3Vec(wI, torque, angular_delta);          // wI (r x J)   (wI symmetric)
  Real angular_point[3];
  Cross3(angular_delta, rel, angular_point);   // (wI(r x J)) x r
  for (int c = 0; c < 3; ++c) {
    const Real rigid_point_delta = rigid_inv_mass * rigid_impulse[c] + angular_point[c];
    out[c] = fluid_inv_mass * dir[c] - rigid_point_delta;
  }
}

}  // namespace

int SolveNoSlipContacts(
    const FluidModelView& fluid,
    RigidBodyContactView& bodies,
    Real* velocities_out,
    Real fluid_inv_mass,
    Real tolerance,
    int max_iterations,
    Real* diagnostics) {
  if (!HasAlignedBoundary(fluid)) return 0;  // no-slip solve is Bender-path only
  const int64_t n = fluid.active_count;
  const int64_t boundary_count = fluid.boundary_count;

  // Build a compact per-body list of valid contact particle indices ONCE (the
  // contact set is fixed for the whole solve -- boundary_positions/normals are
  // computed before this call). This keeps the O(N) scan out of the per-
  // iteration Gauss-Seidel sweep, which then only touches real contacts
  // (typically hundreds, not N). The scan itself is parallelized per body.
  std::vector<std::vector<int64_t>> contacts(static_cast<size_t>(bodies.body_count));
  for (int64_t b = 0; b < bodies.body_count; ++b) {
    if (!bodies.dynamic[b]) continue;
    const int nthreads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<int64_t>> local(static_cast<size_t>(nthreads));
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      auto& mine = local[static_cast<size_t>(tid)];
      #pragma omp for schedule(static) nowait
      for (int64_t i = 0; i < n; ++i) {
        const int64_t slot = b * boundary_count + i;
        if (!(fluid.boundary_volumes[slot] > Real{0})) continue;
        const Real* normal = fluid.boundary_normals + 3 * slot;
        if (!(Dot3(normal, normal) > Real{1.0e-12})) continue;
        mine.push_back(i);
      }
    }
    // Concatenate thread-local lists in deterministic thread order so the
    // Gauss-Seidel sweep order is reproducible run to run.
    auto& body_contacts = contacts[static_cast<size_t>(b)];
    for (auto& v : local) body_contacts.insert(body_contacts.end(), v.begin(), v.end());
  }

  int iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();
  while (iterations < max_iterations && residual > tolerance) {
    residual = Real{0};
    for (int64_t b = 0; b < bodies.body_count; ++b) {
      if (!bodies.dynamic[b]) continue;
      const Real rigid_inv_mass = bodies.inv_mass[b];
      const Real* wI = bodies.world_inertia_inverse + 9 * b;
      Real* body_v = bodies.velocity + 3 * b;
      Real* body_w = bodies.angular_velocity + 3 * b;
      const Real* body_c = bodies.position + 3 * b;
      const std::vector<int64_t>& body_contacts = contacts[static_cast<size_t>(b)];

      // Sequential (Gauss-Seidel) sweep over this body's fluid contacts. Each
      // contact reads the running body velocity/angular velocity and updates
      // both it and the fluid particle in place.
      for (int64_t i : body_contacts) {
        const int64_t slot = b * boundary_count + i;
        const Real* xj = fluid.boundary_positions + 3 * slot;
        const Real* normal = fluid.boundary_normals + 3 * slot;

        Real t1[3], t2[3];
        OrthogonalVectors(normal, t1, t2);

        // Contact point relative to body centre; rigid point velocity there.
        Real rel[3] = {xj[0] - body_c[0], xj[1] - body_c[1], xj[2] - body_c[2]};
        Real wxr[3];
        Cross3(body_w, rel, wxr);
        const Real point_v[3] = {
            body_v[0] + wxr[0], body_v[1] + wxr[1], body_v[2] + wxr[2]};
        const Real* fluid_v = velocities_out + 3 * i;
        const Real rel_v[3] = {
            fluid_v[0] - point_v[0], fluid_v[1] - point_v[1], fluid_v[2] - point_v[2]};
        const Real rhs1 = -Dot3(rel_v, t1);
        const Real rhs2 = -Dot3(rel_v, t2);

        // Effective-mass 2x2 K. K is symmetric (k21 == k12), so only three
        // distinct entries are needed.
        Real k_t1[3], k_t2[3];
        RelativeVelocityDelta(rel, t1, fluid_inv_mass, rigid_inv_mass, wI, k_t1);
        RelativeVelocityDelta(rel, t2, fluid_inv_mass, rigid_inv_mass, wI, k_t2);
        const Real k11 = Dot3(t1, k_t1);
        const Real k12 = Dot3(t1, k_t2);
        const Real k22 = Dot3(t2, k_t2);
        Real det = k11 * k22 - k12 * k12;
        if (std::abs(det) < Real{1.0e-12}) continue;
        const Real lambda1 = (rhs1 * k22 - k12 * rhs2) / det;
        const Real lambda2 = (k11 * rhs2 - rhs1 * k12) / det;
        Real impulse[3] = {
            lambda1 * t1[0] + lambda2 * t2[0],
            lambda1 * t1[1] + lambda2 * t2[1],
            lambda1 * t1[2] + lambda2 * t2[2]};

        // Apply equal and opposite: +impulse to the fluid particle, -impulse
        // (as force through the contact arm) to the rigid body.
        velocities_out[3 * i + 0] += fluid_inv_mass * impulse[0];
        velocities_out[3 * i + 1] += fluid_inv_mass * impulse[1];
        velocities_out[3 * i + 2] += fluid_inv_mass * impulse[2];
        const Real rigid_impulse[3] = {-impulse[0], -impulse[1], -impulse[2]};
        body_v[0] += rigid_inv_mass * rigid_impulse[0];
        body_v[1] += rigid_inv_mass * rigid_impulse[1];
        body_v[2] += rigid_inv_mass * rigid_impulse[2];
        Real arm_torque[3];
        Cross3(rel, rigid_impulse, arm_torque);
        Real dw[3];
        Mat3Vec(wI, arm_torque, dw);
        body_w[0] += dw[0];
        body_w[1] += dw[1];
        body_w[2] += dw[2];
      }

      // Residual for this body: worst-case remaining tangential contact speed.
      // Pure read-only max-reduction over the body's compact contact list --
      // unlike the sequential impulse sweep above, this parallelizes safely.
      Real body_residual = Real{0};
      const int64_t nc = static_cast<int64_t>(body_contacts.size());
      #pragma omp parallel for reduction(max:body_residual) schedule(static)
      for (int64_t c = 0; c < nc; ++c) {
        const int64_t i = body_contacts[static_cast<size_t>(c)];
        const int64_t slot = b * boundary_count + i;
        const Real* xj = fluid.boundary_positions + 3 * slot;
        const Real* normal = fluid.boundary_normals + 3 * slot;
        Real rel[3] = {xj[0] - body_c[0], xj[1] - body_c[1], xj[2] - body_c[2]};
        Real wxr[3];
        Cross3(body_w, rel, wxr);
        const Real point_v[3] = {
            body_v[0] + wxr[0], body_v[1] + wxr[1], body_v[2] + wxr[2]};
        const Real* fluid_v = velocities_out + 3 * i;
        Real rel_v[3] = {
            fluid_v[0] - point_v[0], fluid_v[1] - point_v[1], fluid_v[2] - point_v[2]};
        const Real vn = Dot3(rel_v, normal);
        Real tang[3] = {
            rel_v[0] - vn * normal[0], rel_v[1] - vn * normal[1], rel_v[2] - vn * normal[2]};
        body_residual = std::max(body_residual, std::sqrt(Dot3(tang, tang)));
      }
      residual = std::max(residual, body_residual);
    }
    ++iterations;
  }

  if (diagnostics != nullptr) {
    diagnostics[24] = static_cast<Real>(iterations);
    diagnostics[25] = residual;
  }
  return iterations;
}

}  // namespace hagelslag
