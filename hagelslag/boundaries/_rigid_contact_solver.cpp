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

}  // namespace

int SolveRigidContactsBatched(
    const Real* contact_points,
    const Real* contact_normals,
    const Real* contact_gaps,
    const Real* contact_weights,
    const int32_t* contact_body_a,
    const int32_t* contact_body_b,
    int64_t contact_count,
    int64_t body_count,
    const Real* dyn_position,
    const Real* dyn_rotation,
    const Real* dyn_inv_mass,
    const Real* dyn_wI,
    Real* dyn_velocity,
    Real* dyn_angular_velocity,
    Real dt,
    Real tolerance,
    int max_iterations,
    Real* diagnostics) {
  struct Contact {
    int32_t body_a;
    int32_t body_b;
    Real r_a[3];
    Real r_b[3];
    Real n[3];
    Real weight;
    Real effective_mass_inverse;
    Real target_vn;
  };
  const int nthreads = std::max(1, omp_get_max_threads());
  std::vector<std::vector<Contact>> local(static_cast<size_t>(nthreads));
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    auto& mine = local[static_cast<size_t>(tid)];
    #pragma omp for schedule(static) nowait
    for (int64_t i = 0; i < contact_count; ++i) {
      const int32_t a = contact_body_a[i];
      const int32_t b = contact_body_b[i];
      if (a < 0 || a >= body_count || b >= body_count || a == b ||
          !(contact_weights[i] > Real{0}) || !(dyn_inv_mass[a] > Real{0})) continue;
      Contact c;
      c.body_a = a;
      c.body_b = b;
      const Real* point = contact_points + 3 * i;
      const Real* normal = contact_normals + 3 * i;
      for (int k = 0; k < 3; ++k) {
        c.n[k] = normal[k];
        c.r_a[k] = point[k] - dyn_position[3 * a + k];
        c.r_b[k] = b >= 0 ? point[k] - dyn_position[3 * b + k] : Real{0};
      }
      Real wa_cross_ra[3];
      Cross3(dyn_angular_velocity + 3 * a, c.r_a, wa_cross_ra);
      Real relative_velocity[3] = {
          dyn_velocity[3 * a] + wa_cross_ra[0],
          dyn_velocity[3 * a + 1] + wa_cross_ra[1],
          dyn_velocity[3 * a + 2] + wa_cross_ra[2]};
      if (b >= 0) {
        Real wb_cross_rb[3];
        Cross3(dyn_angular_velocity + 3 * b, c.r_b, wb_cross_rb);
        for (int k = 0; k < 3; ++k) relative_velocity[k] -= dyn_velocity[3 * b + k] + wb_cross_rb[k];
      }
      const Real free_normal_velocity = Dot3(relative_velocity, c.n);
      if (contact_gaps[i] > Real{0} && contact_gaps[i] + dt * free_normal_velocity >= Real{0}) continue;
      c.target_vn = -contact_gaps[i] / dt;
      c.weight = contact_weights[i];
      Real rxn[3], wIrxn[3];
      Cross3(c.r_a, c.n, rxn);
      Mat3Vec(dyn_wI + 9 * a, rxn, wIrxn);
      c.effective_mass_inverse = dyn_inv_mass[a] + Dot3(rxn, wIrxn);
      if (b >= 0 && dyn_inv_mass[b] > Real{0}) {
        Cross3(c.r_b, c.n, rxn);
        Mat3Vec(dyn_wI + 9 * b, rxn, wIrxn);
        c.effective_mass_inverse += dyn_inv_mass[b] + Dot3(rxn, wIrxn);
      }
      if (c.effective_mass_inverse > Real{1.0e-12}) mine.push_back(c);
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
  // Projected solve of the discrete interface complementarity problem.  All
  // surface samples read the same rigid velocity, then their integrated
  // impulse is applied once.  This makes the result independent of contact
  // ordering and preserves the zero torque of a symmetric pressure field.
  //
  // H = W J M^-1 J^T W is the dual Hessian.  trace(H) bounds its largest
  // eigenvalue because H is positive semidefinite, so 1/trace(H) is the
  // non-tuned stable step for projected gradient on this convex problem.
  // The dual Hessian is block diagonal across disconnected body-contact
  // components. Use the trace bound of each exact component so adding
  // independent bodies does not slow convergence, while all components still
  // advance in the same iteration and share one global residual.
  std::vector<int32_t> parent(static_cast<size_t>(body_count));
  for (int32_t b = 0; b < body_count; ++b) parent[static_cast<size_t>(b)] = b;
  auto find_root = [&](int32_t body) {
    int32_t root = body;
    while (parent[static_cast<size_t>(root)] != root) root = parent[static_cast<size_t>(root)];
    while (parent[static_cast<size_t>(body)] != body) {
      const int32_t next = parent[static_cast<size_t>(body)];
      parent[static_cast<size_t>(body)] = root;
      body = next;
    }
    return root;
  };
  for (const Contact& contact : contacts) {
    if (contact.body_b < 0) continue;
    const int32_t root_a = find_root(contact.body_a);
    const int32_t root_b = find_root(contact.body_b);
    if (root_a != root_b) parent[static_cast<size_t>(root_b)] = root_a;
  }
  for (int32_t b = 0; b < body_count; ++b) parent[static_cast<size_t>(b)] = find_root(b);
  std::vector<double> component_trace(static_cast<size_t>(body_count), 0.0);
  for (const Contact& contact : contacts) {
    component_trace[static_cast<size_t>(parent[static_cast<size_t>(contact.body_a)])] +=
        static_cast<double>(contact.weight) * contact.weight * contact.effective_mass_inverse;
  }
  std::vector<double> inverse_component_trace(static_cast<size_t>(body_count), 0.0);
  double total_hessian_trace = 0.0;
  for (int32_t b = 0; b < body_count; ++b) {
    const double trace = component_trace[static_cast<size_t>(b)];
    total_hessian_trace += trace;
    if (trace > 1.0e-20) inverse_component_trace[static_cast<size_t>(b)] = 1.0 / trace;
  }
  if (!(total_hessian_trace > 1.0e-20)) {
    if (diagnostics != nullptr) {
      diagnostics[27] = 0;
      diagnostics[28] = 0;
      diagnostics[30] = static_cast<Real>(nc);
    }
    return 0;
  }
  int iterations = 0;
  Real residual = std::numeric_limits<Real>::infinity();

  while (iterations < max_iterations && residual > tolerance) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      const Real* v = dyn_velocity + 3 * contact.body_a;
      const Real* w = dyn_angular_velocity + 3 * contact.body_a;
      const Real* n = contact.n;
      Real wxr[3];
      Cross3(w, contact.r_a, wxr);
      Real relative[3] = {v[0] + wxr[0], v[1] + wxr[1], v[2] + wxr[2]};
      if (contact.body_b >= 0) {
        const Real* vb = dyn_velocity + 3 * contact.body_b;
        Real wb_cross_rb[3];
        Cross3(dyn_angular_velocity + 3 * contact.body_b, contact.r_b, wb_cross_rb);
        for (int k = 0; k < 3; ++k) relative[k] -= vb[k] + wb_cross_rb[k];
      }
      const Real vn = Dot3(relative, n);
      const Real deficit = contact.target_vn - vn;
      const double old_pressure = pressure_impulse[static_cast<size_t>(c)];
      const double new_pressure = std::max(
          old_pressure + inverse_component_trace[static_cast<size_t>(
              parent[static_cast<size_t>(contact.body_a)])] * contact.weight * deficit,
          0.0);
      pressure_impulse[static_cast<size_t>(c)] = new_pressure;
      delta_pressure[static_cast<size_t>(c)] = new_pressure - old_pressure;
    }

    std::vector<double> impulse_scratch(
        static_cast<size_t>(nthreads) * static_cast<size_t>(body_count) * 6, 0.0);
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      #pragma omp for schedule(static)
      for (int64_t c = 0; c < nc; ++c) {
        const Contact& contact = contacts[static_cast<size_t>(c)];
        const double integrated_pressure = contact.weight * delta_pressure[static_cast<size_t>(c)];
        const double impulse[3] = {
            integrated_pressure * contact.n[0], integrated_pressure * contact.n[1],
            integrated_pressure * contact.n[2]};
        double* out = impulse_scratch.data() + 6 * (static_cast<int64_t>(tid) * body_count + contact.body_a);
        out[0] += impulse[0]; out[1] += impulse[1]; out[2] += impulse[2];
        out[3] += contact.r_a[1] * impulse[2] - contact.r_a[2] * impulse[1];
        out[4] += contact.r_a[2] * impulse[0] - contact.r_a[0] * impulse[2];
        out[5] += contact.r_a[0] * impulse[1] - contact.r_a[1] * impulse[0];
        if (contact.body_b >= 0) {
          out = impulse_scratch.data() + 6 * (static_cast<int64_t>(tid) * body_count + contact.body_b);
          out[0] -= impulse[0]; out[1] -= impulse[1]; out[2] -= impulse[2];
          out[3] -= contact.r_b[1] * impulse[2] - contact.r_b[2] * impulse[1];
          out[4] -= contact.r_b[2] * impulse[0] - contact.r_b[0] * impulse[2];
          out[5] -= contact.r_b[0] * impulse[1] - contact.r_b[1] * impulse[0];
        }
      }
    }
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < body_count; ++b) {
      double impulse[6] = {0, 0, 0, 0, 0, 0};
      for (int t = 0; t < nthreads; ++t) {
        const double* in = impulse_scratch.data() + 6 * (static_cast<int64_t>(t) * body_count + b);
        for (int k = 0; k < 6; ++k) impulse[k] += in[k];
      }
      Real* v = dyn_velocity + 3 * b;
      Real* w = dyn_angular_velocity + 3 * b;
      v[0] += static_cast<Real>(dyn_inv_mass[b] * impulse[0]);
      v[1] += static_cast<Real>(dyn_inv_mass[b] * impulse[1]);
      v[2] += static_cast<Real>(dyn_inv_mass[b] * impulse[2]);
      const Real angular_impulse[3] = {
          static_cast<Real>(impulse[3]), static_cast<Real>(impulse[4]), static_cast<Real>(impulse[5])};
      Real wdelta[3];
      Mat3Vec(dyn_wI + 9 * b, angular_impulse, wdelta);
      w[0] += wdelta[0]; w[1] += wdelta[1]; w[2] += wdelta[2];
    }
    residual = Real{0};
    #pragma omp parallel for schedule(static) reduction(max : residual)
    for (int64_t c = 0; c < nc; ++c) {
      const Contact& contact = contacts[static_cast<size_t>(c)];
      const Real* v = dyn_velocity + 3 * contact.body_a;
      const Real* w = dyn_angular_velocity + 3 * contact.body_a;
      Real wxr[3];
      Cross3(w, contact.r_a, wxr);
      Real relative[3] = {v[0] + wxr[0], v[1] + wxr[1], v[2] + wxr[2]};
      if (contact.body_b >= 0) {
        const Real* vb = dyn_velocity + 3 * contact.body_b;
        Real wb_cross_rb[3];
        Cross3(dyn_angular_velocity + 3 * contact.body_b, contact.r_b, wb_cross_rb);
        for (int k = 0; k < 3; ++k) relative[k] -= vb[k] + wb_cross_rb[k];
      }
      const Real vn = Dot3(relative, contact.n);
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
