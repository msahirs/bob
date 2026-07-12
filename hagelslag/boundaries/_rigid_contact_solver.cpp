#include "hagelslag/boundaries/_rigid_contact_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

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

}  // namespace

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
    const bool* closed_faces,
    const Real* con_position,
    const Real* con_rotation,
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics) {
  // Each box face is a separate half-space constraint. This preserves the
  // correct normal cone at edges/corners and uses the implicit end-step gap
  // g + dt*J*u >= 0, so a crossing is handled before penetration occurs.
  struct Contact {
    Real r[3];  // contact point relative to the dynamic body's centre of mass
    Real n[3];  // world outward normal (points from the wall into the interior)
    Real weight;  // surface quadrature area assigned to this contact
    Real effective_mass_inverse;  // J M^-1 J^T at this surface sample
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
      const Real r[3] = {
          world[0] - dyn_position[0],
          world[1] - dyn_position[1],
          world[2] - dyn_position[2]};
      Real wxr[3];
      Cross3(dyn_angular_velocity, r, wxr);
      const Real point_velocity[3] = {
          dyn_velocity[0] + wxr[0],
          dyn_velocity[1] + wxr[1],
          dyn_velocity[2] + wxr[2]};
      const Real gaps[6] = {
          con_local[0] - box_min[0], box_max[0] - con_local[0],
          con_local[1] - box_min[1], box_max[1] - con_local[1],
          con_local[2] - box_min[2], box_max[2] - con_local[2]};
      for (int face = 0; face < 6; ++face) {
        if (!closed_faces[face]) continue;
        Contact c;
        Real n_local[3] = {0, 0, 0};
        const int axis = face / 2;
        n_local[axis] = (face % 2 == 0) ? Real{1} : Real{-1};
        RotateLocalToWorld(con_rotation, n_local, c.n);
        const Real free_normal_velocity = Dot3(point_velocity, c.n);
        if (gaps[face] + dt * free_normal_velocity >= Real{0}) continue;
        c.r[0] = r[0];
        c.r[1] = r[1];
        c.r[2] = r[2];
        c.target_vn = -gaps[face] / dt;
        c.weight = surface_weights[i];
        Real rxn[3], wIrxn[3];
        Cross3(c.r, c.n, rxn);
        Mat3Vec(dyn_wI, rxn, wIrxn);
        c.effective_mass_inverse = dyn_inv_mass + Dot3(rxn, wIrxn);
        if (c.effective_mass_inverse > Real{1.0e-12}) mine.push_back(c);
      }
    }
  }
  std::vector<size_t> offsets(static_cast<size_t>(nthreads) + 1, 0);
  for (int t = 0; t < nthreads; ++t) {
    offsets[static_cast<size_t>(t) + 1] = offsets[static_cast<size_t>(t)] + local[static_cast<size_t>(t)].size();
  }
  std::vector<Contact> contacts(offsets.back());
  #pragma omp parallel for schedule(static)
  for (int t = 0; t < nthreads; ++t) {
    std::copy(local[static_cast<size_t>(t)].begin(), local[static_cast<size_t>(t)].end(),
              contacts.begin() + static_cast<std::ptrdiff_t>(offsets[static_cast<size_t>(t)]));
  }
  const int64_t nc = static_cast<int64_t>(contacts.size());
  if (nc == 0) {
    if (diagnostics != nullptr) { diagnostics[27] = 0; diagnostics[28] = 0; }
    return 0;
  }

  // Non-negative normal pressure-impulse density at every surface sample.
  // Its quadrature integral gives the body's linear/angular impulse.
  std::vector<double> pressure_impulse(static_cast<size_t>(nc), 0.0);
  std::vector<double> delta_pressure(static_cast<size_t>(nc), 0.0);
  Real* v = dyn_velocity;
  Real* w = dyn_angular_velocity;

  // Projected solve of the discrete interface complementarity problem.  All
  // surface samples read the same rigid velocity, then their integrated
  // impulse is applied once.  This makes the result independent of contact
  // ordering and preserves the zero torque of a symmetric pressure field.
  //
  // H = W J M^-1 J^T W is the dual Hessian.  trace(H) bounds its largest
  // eigenvalue because H is positive semidefinite, so 1/trace(H) is the
  // non-tuned stable step for projected gradient on this convex problem.
  double hessian_trace = 0.0;
  #pragma omp parallel for reduction(+:hessian_trace) schedule(static)
  for (int64_t c = 0; c < nc; ++c) {
    const Contact& contact = contacts[static_cast<size_t>(c)];
    hessian_trace += static_cast<double>(contact.weight) * contact.weight * contact.effective_mass_inverse;
  }
  if (!(hessian_trace > 1.0e-20)) {
    if (diagnostics != nullptr) {
      diagnostics[27] = 0;
      diagnostics[28] = 0;
      diagnostics[30] = static_cast<Real>(nc);
    }
    return 0;
  }
  const double inverse_hessian_trace = 1.0 / hessian_trace;
  int iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();

  while (iterations < max_iterations && residual > tolerance) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      const Real* r = contact.r;
      const Real* n = contact.n;
      Real wxr[3];
      Cross3(w, r, wxr);
      const Real vn = (v[0] + wxr[0]) * n[0] + (v[1] + wxr[1]) * n[1] + (v[2] + wxr[2]) * n[2];
      const Real deficit = contact.target_vn - vn;
      const double old_pressure = pressure_impulse[static_cast<size_t>(c)];
      const double new_pressure = std::max(
          old_pressure + inverse_hessian_trace * contact.weight * deficit,
          0.0);
      pressure_impulse[static_cast<size_t>(c)] = new_pressure;
      delta_pressure[static_cast<size_t>(c)] = new_pressure - old_pressure;
    }

    double linear_x = 0, linear_y = 0, linear_z = 0;
    double angular_x = 0, angular_y = 0, angular_z = 0;
    #pragma omp parallel for reduction(+:linear_x,linear_y,linear_z,angular_x,angular_y,angular_z) schedule(static)
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      const double integrated_pressure = contact.weight * delta_pressure[static_cast<size_t>(c)];
      const double impulse[3] = {
          integrated_pressure * contact.n[0],
          integrated_pressure * contact.n[1],
          integrated_pressure * contact.n[2]};
      linear_x += impulse[0];
      linear_y += impulse[1];
      linear_z += impulse[2];
      angular_x += contact.r[1] * impulse[2] - contact.r[2] * impulse[1];
      angular_y += contact.r[2] * impulse[0] - contact.r[0] * impulse[2];
      angular_z += contact.r[0] * impulse[1] - contact.r[1] * impulse[0];
    }
    v[0] += static_cast<Real>(dyn_inv_mass * linear_x);
    v[1] += static_cast<Real>(dyn_inv_mass * linear_y);
    v[2] += static_cast<Real>(dyn_inv_mass * linear_z);
    const Real angular_impulse_real[3] = {
        static_cast<Real>(angular_x),
        static_cast<Real>(angular_y),
        static_cast<Real>(angular_z)};
    Real wdelta[3];
    Mat3Vec(dyn_wI, angular_impulse_real, wdelta);
    w[0] += wdelta[0];
    w[1] += wdelta[1];
    w[2] += wdelta[2];
    residual = Real{0};
    #pragma omp parallel for schedule(static) reduction(max : residual)
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      Real wxr[3];
      Cross3(w, contact.r, wxr);
      const Real vn = (v[0] + wxr[0]) * contact.n[0]
          + (v[1] + wxr[1]) * contact.n[1]
          + (v[2] + wxr[2]) * contact.n[2];
      const Real deficit = contact.target_vn - vn;
      const Real error = dt * (pressure_impulse[static_cast<size_t>(c)] > 0.0
          ? std::abs(deficit) : std::max(deficit, Real{0}));
      residual = std::max(residual, error);
    }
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
