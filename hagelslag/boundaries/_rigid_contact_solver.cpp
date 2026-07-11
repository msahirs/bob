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

// World point -> body local, using the WorldToLocal convention shared with
// _bender_boundary.cpp: rotation is stored world-to-local (row major), so
// local[j] = sum_i (x-position)[i] * rotation[i*3+j].
inline void WorldToLocalPoint(const Real* rotation, const Real* position, const Real* x, Real* local) {
  const Real rel[3] = {x[0] - position[0], x[1] - position[1], x[2] - position[2]};
  local[0] = rel[0] * rotation[0] + rel[1] * rotation[3] + rel[2] * rotation[6];
  local[1] = rel[0] * rotation[1] + rel[1] * rotation[4] + rel[2] * rotation[7];
  local[2] = rel[0] * rotation[2] + rel[1] * rotation[5] + rel[2] * rotation[8];
}

// Body local point -> world (inverse of WorldToLocalPoint).
inline void LocalToWorldPoint(const Real* rotation, const Real* position, const Real* local, Real* x) {
  x[0] = local[0] * rotation[0] + local[1] * rotation[1] + local[2] * rotation[2] + position[0];
  x[1] = local[0] * rotation[3] + local[1] * rotation[4] + local[2] * rotation[5] + position[1];
  x[2] = local[0] * rotation[6] + local[1] * rotation[7] + local[2] * rotation[8] + position[2];
}

// Rotate a body-local vector into world (no translation).
inline void RotateLocalToWorld(const Real* rotation, const Real* v, Real* out) {
  out[0] = v[0] * rotation[0] + v[1] * rotation[1] + v[2] * rotation[2];
  out[1] = v[0] * rotation[3] + v[1] * rotation[4] + v[2] * rotation[5];
  out[2] = v[0] * rotation[6] + v[1] * rotation[7] + v[2] * rotation[8];
}

// Signed distance + outward normal (box's local frame) of local point x against
// an axis-aligned box [box_min, box_max]. Exact port of
// volume_map.box_signed_distance_and_normal (all-closed-faces case): positive
// distance outside the box, negative inside; normal points out of the box.
inline Real BoxSignedDistanceAndNormal(
    const Real* x, const Real* box_min, const Real* box_max, Real map_thickness, Real* normal) {
  Real center[3], half[3], q[3];
  bool outside = false;
  for (int c = 0; c < 3; ++c) {
    center[c] = Real{0.5} * (box_min[c] + box_max[c]);
    half[c] = Real{0.5} * (box_max[c] - box_min[c]);
    q[c] = std::abs(x[c] - center[c]) - half[c];
    if (q[c] > Real{0}) outside = true;
  }
  if (outside) {
    Real positive[3] = {std::max(q[0], Real{0}), std::max(q[1], Real{0}), std::max(q[2], Real{0})};
    const Real len = std::sqrt(Dot3(positive, positive));
    const Real inv = Real{1} / std::max(len, Real{1.0e-12});
    for (int c = 0; c < 3; ++c) {
      const Real s = (x[c] > center[c]) ? Real{1} : ((x[c] < center[c]) ? Real{-1} : Real{0});
      normal[c] = -(positive[c] * s) * inv;
    }
    return -len - map_thickness;
  }
  const Real df[6] = {
      x[0] - box_min[0], box_max[0] - x[0],
      x[1] - box_min[1], box_max[1] - x[1],
      x[2] - box_min[2], box_max[2] - x[2]};
  Real face_dist = df[0];
  for (int f = 1; f < 6; ++f) face_dist = std::min(face_dist, df[f]);
  Real nrm[3];
  for (int a = 0; a < 3; ++a) {
    const Real near_lo = (std::abs(df[2 * a] - face_dist) <= Real{1.0e-6}) ? Real{1} : Real{0};
    const Real near_hi = (std::abs(df[2 * a + 1] - face_dist) <= Real{1.0e-6}) ? Real{1} : Real{0};
    nrm[a] = near_lo - near_hi;
  }
  const Real nlen = std::sqrt(Dot3(nrm, nrm));
  const Real ninv = Real{1} / std::max(nlen, Real{1.0e-12});
  normal[0] = nrm[0] * ninv; normal[1] = nrm[1] * ninv; normal[2] = nrm[2] * ninv;
  return face_dist - map_thickness;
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

int SolveStaticBoxContacts(
    const Real* surface_local,
    const Real* surface_weights,
    int64_t sample_count,
    const Real* dyn_position,
    const Real* dyn_rotation,
    Real dyn_inv_mass,
    const Real* dyn_wI,
    Real* dyn_velocity,
    Real* dyn_angular_velocity,
    const Real* box_min,
    const Real* box_max,
    const Real* con_position,
    const Real* con_rotation,
    Real map_thickness,
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics) {
  // Pre-pass (parallel): for each dynamic-body surface sample, find the world
  // contact point, its container-box signed distance + world normal, and keep
  // only the penetrating ones (distance <= 0) as compact contact records. The
  // contact set is fixed for the whole solve (the body pose does not change
  // during the velocity solve), so this is computed once.
  struct Contact {
    Real r[3];  // contact point relative to the dynamic body's centre of mass
    Real n[3];  // world outward normal (points from the wall into the interior)
    Real weight;  // surface quadrature area assigned to this contact
    Real a_ii;  // diagonal Delassus term for pressure impulse density
    Real target_vn;
  };
  const int nthreads = std::max(1, omp_get_max_threads());
  std::vector<std::vector<Contact>> local(static_cast<size_t>(nthreads));
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    auto& mine = local[static_cast<size_t>(tid)];
    #pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < sample_count; ++i) {
      if (!(surface_weights[i] > Real{0})) continue;
      Real world[3];
      LocalToWorldPoint(dyn_rotation, dyn_position, surface_local + 3 * i, world);
      Real con_local[3];
      WorldToLocalPoint(con_rotation, con_position, world, con_local);
      Real n_local[3];
      const Real dist = BoxSignedDistanceAndNormal(con_local, box_min, box_max, map_thickness, n_local);
      if (dist > Real{0}) continue;  // outside the container contact surface
      Contact c;
      RotateLocalToWorld(con_rotation, n_local, c.n);
      const Real nlen2 = Dot3(c.n, c.n);
      if (!(nlen2 > Real{1.0e-12})) continue;
      c.r[0] = world[0] - dyn_position[0];
      c.r[1] = world[1] - dyn_position[1];
      c.r[2] = world[2] - dyn_position[2];
      c.weight = surface_weights[i];
      // A pressure-impulse density lambda is integrated with the local surface
      // quadrature weight. No contact-count or lumped mass is introduced.
      Real rxn[3], wIrxn[3];
      Cross3(c.r, c.n, rxn);
      Mat3Vec(dyn_wI, rxn, wIrxn);
      c.a_ii = c.weight * (dyn_inv_mass + Dot3(rxn, wIrxn));
      if (!(c.a_ii > Real{1.0e-12})) continue;
      c.target_vn = std::max(-dist, Real{0}) / dt;
      mine.push_back(c);
    }
  }
  std::vector<Contact> contacts;
  for (auto& v : local) contacts.insert(contacts.end(), v.begin(), v.end());
  const int64_t nc = static_cast<int64_t>(contacts.size());
  if (nc == 0) {
    if (diagnostics != nullptr) { diagnostics[27] = 0; diagnostics[28] = 0; }
    return 0;
  }

  // Accumulated non-negative normal impulses, warm-started at zero.
  std::vector<Real> lambdas(static_cast<size_t>(nc), Real{0});
  Real* v = dyn_velocity;
  Real* w = dyn_angular_velocity;

  // Projected Gauss-Seidel: each contact sees the immediately corrected rigid
  // velocity. This is the implicit sequential-impulse LCP solve; every
  // contact uses its own physical effective mass, never a contact-count or
  // lumped-mass scaling.
  int iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();

  while (iterations < max_iterations && residual > tolerance) {
    Real worst = Real{0};
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      const Real* r = contact.r;
      const Real* n = contact.n;
      Real wxr[3];
      Cross3(w, r, wxr);
      const Real vn = (v[0] + wxr[0]) * n[0] + (v[1] + wxr[1]) * n[1] + (v[2] + wxr[2]) * n[2];
      const Real deficit = contact.target_vn - vn;
      worst = std::max(worst, deficit);
      Real new_lambda = lambdas[static_cast<size_t>(c)] + deficit / contact.a_ii;
      if (new_lambda < Real{0}) new_lambda = Real{0};
      const Real dlam = new_lambda - lambdas[static_cast<size_t>(c)];
      lambdas[static_cast<size_t>(c)] = new_lambda;
      const Real impulse[3] = {
          contact.weight * dlam * n[0],
          contact.weight * dlam * n[1],
          contact.weight * dlam * n[2]};
      v[0] += dyn_inv_mass * impulse[0];
      v[1] += dyn_inv_mass * impulse[1];
      v[2] += dyn_inv_mass * impulse[2];
      Real torque[3], wdelta[3];
      Cross3(r, impulse, torque);
      Mat3Vec(dyn_wI, torque, wdelta);
      w[0] += wdelta[0]; w[1] += wdelta[1]; w[2] += wdelta[2];
    }
    residual = worst;
    ++iterations;
  }

  if (diagnostics != nullptr) {
    diagnostics[27] = static_cast<Real>(iterations);
    diagnostics[28] = residual;
    diagnostics[30] = static_cast<Real>(nc);
  }
  return iterations;
}

}  // namespace hagelslag
