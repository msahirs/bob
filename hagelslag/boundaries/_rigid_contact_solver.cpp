#include "hagelslag/boundaries/_rigid_contact_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <omp.h>

#include "hagelslag/boundaries/_rigid_vec3.h"

namespace hagelslag {
namespace {

inline void Mat3Vec(const Real *m, const Real *v, Real *out) {
  out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

inline double Dot3Double(const Real *a, const Real *b) {
  return static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1] +
         static_cast<double>(a[2]) * b[2];
}

struct Contact {
  int32_t a;
  int32_t b;
  Real ra[3];
  Real rb[3];
  Real n[3];
  Real angular_a[3];
  Real angular_b[3];
  Real inverse_mass;
  Real target;
};

inline Real ContactVelocity(const Contact &contact, const Real *velocity,
                            const Real *angular_velocity) {
  Real relative[3] = {velocity[3 * contact.a], velocity[3 * contact.a + 1],
                      velocity[3 * contact.a + 2]};
  Real result = Dot3(relative, contact.n) +
                Dot3(angular_velocity + 3 * contact.a, contact.angular_a);
  if (contact.b >= 0) {
    result -= Dot3(velocity + 3 * contact.b, contact.n) +
              Dot3(angular_velocity + 3 * contact.b, contact.angular_b);
  }
  return result;
}

inline double
ContactVelocityDouble(const Contact &contact,
                      const std::vector<double> &velocity,
                      const std::vector<double> &angular_velocity) {
  double result = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    result += contact.n[axis] * velocity[3 * contact.a + axis] +
              contact.angular_a[axis] * angular_velocity[3 * contact.a + axis];
  }
  if (contact.b >= 0) {
    for (int axis = 0; axis < 3; ++axis) {
      result -=
          contact.n[axis] * velocity[3 * contact.b + axis] +
          contact.angular_b[axis] * angular_velocity[3 * contact.b + axis];
    }
  }
  return result;
}

inline void ApplyImpulseDouble(const Contact &contact, double impulse,
                               const Real *inv_mass,
                               const Real *world_inertia_inverse,
                               std::vector<double> *velocity,
                               std::vector<double> *angular_velocity) {
  if (impulse == 0.0)
    return;
  auto apply = [&](int32_t body, const Real *angular, double sign) {
    if (body < 0 || !(inv_mass[body] > Real{0}))
      return;
    for (int axis = 0; axis < 3; ++axis) {
      (*velocity)[3 * body + axis] +=
          sign * impulse * inv_mass[body] * contact.n[axis];
    }
    const Real *inertia = world_inertia_inverse + 9 * body;
    const double torque[3] = {sign * impulse * angular[0],
                              sign * impulse * angular[1],
                              sign * impulse * angular[2]};
    for (int row = 0; row < 3; ++row) {
      (*angular_velocity)[3 * body + row] += inertia[3 * row] * torque[0] +
                                             inertia[3 * row + 1] * torque[1] +
                                             inertia[3 * row + 2] * torque[2];
    }
  };
  apply(contact.a, contact.angular_a, 1.0);
  apply(contact.b, contact.angular_b, -1.0);
}

inline double BodyCoupling(int32_t body, double first_sign,
                           const Contact &first, const Real *first_angular,
                           double second_sign, const Contact &second,
                           const Real *second_angular, const Real *inv_mass,
                           const Real *world_inertia_inverse) {
  if (body < 0 || !(inv_mass[body] > Real{0}))
    return 0.0;
  const Real *inertia = world_inertia_inverse + 9 * body;
  const double transformed[3] = {
      inertia[0] * second_angular[0] + inertia[1] * second_angular[1] +
          inertia[2] * second_angular[2],
      inertia[3] * second_angular[0] + inertia[4] * second_angular[1] +
          inertia[5] * second_angular[2],
      inertia[6] * second_angular[0] + inertia[7] * second_angular[1] +
          inertia[8] * second_angular[2]};
  const double angular = first_angular[0] * transformed[0] +
                         first_angular[1] * transformed[1] +
                         first_angular[2] * transformed[2];
  return first_sign * second_sign *
         (static_cast<double>(inv_mass[body]) * Dot3Double(first.n, second.n) +
          angular);
}

inline double ContactCoupling(const Contact &first, const Contact &second,
                              const Real *inv_mass,
                              const Real *world_inertia_inverse) {
  double result = 0.0;
  if (first.a == second.a) {
    result += BodyCoupling(first.a, 1.0, first, first.angular_a, 1.0, second,
                           second.angular_a, inv_mass, world_inertia_inverse);
  }
  if (first.a == second.b) {
    result += BodyCoupling(first.a, 1.0, first, first.angular_a, -1.0, second,
                           second.angular_b, inv_mass, world_inertia_inverse);
  }
  if (first.b >= 0 && first.b == second.a) {
    result += BodyCoupling(first.b, -1.0, first, first.angular_b, 1.0, second,
                           second.angular_a, inv_mass, world_inertia_inverse);
  }
  if (first.b >= 0 && first.b == second.b) {
    result += BodyCoupling(first.b, -1.0, first, first.angular_b, -1.0, second,
                           second.angular_b, inv_mass, world_inertia_inverse);
  }
  return result;
}

} // namespace

int solveRigidContactsBatched(
    const Real *contact_points, const Real *contact_normals,
    const Real *contact_gaps, const Real *contact_weights,
    const Real *contact_angular_a, const Real *contact_angular_b,
    const int32_t *contact_body_a, const int32_t *contact_body_b,
    int64_t contact_count, int64_t body_count, const Real *dyn_position,
    const Real *dyn_rotation, const Real *dyn_inv_mass, const Real *dyn_wI,
    Real *dyn_velocity, Real *dyn_angular_velocity, Real dt, Real tolerance,
    int max_iterations, Real *diagnostics) {
  (void)dyn_rotation;
  const int threads = std::max(1, omp_get_max_threads());
  std::vector<std::vector<Contact>> local(static_cast<size_t>(threads));
#pragma omp parallel
  {
    auto &output = local[static_cast<size_t>(omp_get_thread_num())];
#pragma omp for schedule(static) nowait
    for (int64_t row = 0; row < contact_count; ++row) {
      const int32_t a = contact_body_a[row];
      const int32_t b = contact_body_b[row];
      if (a < 0 || a >= body_count || b >= body_count || a == b ||
          !(contact_weights[row] > Real{0}) || !(dyn_inv_mass[a] > Real{0}))
        continue;
      Contact contact{};
      contact.a = a;
      contact.b = b;
      const Real *point = contact_points + 3 * row;
      const Real *normal = contact_normals + 3 * row;
      for (int axis = 0; axis < 3; ++axis) {
        contact.n[axis] = normal[axis];
        contact.ra[axis] = point[axis] - dyn_position[3 * a + axis];
        contact.rb[axis] =
            b >= 0 ? point[axis] - dyn_position[3 * b + axis] : Real{0};
      }
      if (contact_angular_a != nullptr) {
        for (int axis = 0; axis < 3; ++axis) {
          contact.angular_a[axis] = contact_angular_a[3 * row + axis];
          contact.angular_b[axis] =
              b >= 0 ? contact_angular_b[3 * row + axis] : Real{0};
        }
      } else {
        Cross3(contact.ra, contact.n, contact.angular_a);
        if (b >= 0) {
          Cross3(contact.rb, contact.n, contact.angular_b);
        }
      }
      const Real free_normal_velocity =
          ContactVelocity(contact, dyn_velocity, dyn_angular_velocity);
      if (contact_angular_a == nullptr && contact_gaps[row] > tolerance &&
          contact_gaps[row] + dt * free_normal_velocity >= Real{0})
        continue;
      contact.target = -contact_gaps[row] / dt;
      Real transformed[3];
      Mat3Vec(dyn_wI + 9 * a, contact.angular_a, transformed);
      contact.inverse_mass =
          dyn_inv_mass[a] + Dot3(contact.angular_a, transformed);
      if (b >= 0 && dyn_inv_mass[b] > Real{0}) {
        Mat3Vec(dyn_wI + 9 * b, contact.angular_b, transformed);
        contact.inverse_mass +=
            dyn_inv_mass[b] + Dot3(contact.angular_b, transformed);
      }
      if (contact.inverse_mass > Real{0})
        output.push_back(contact);
    }
  }
  std::vector<size_t> offset(static_cast<size_t>(threads) + 1, 0);
  for (int thread = 0; thread < threads; ++thread)
    offset[static_cast<size_t>(thread) + 1] =
        offset[static_cast<size_t>(thread)] +
        local[static_cast<size_t>(thread)].size();
  std::vector<Contact> contacts(offset.back());
#pragma omp parallel for schedule(static)
  for (int thread = 0; thread < threads; ++thread) {
    std::copy(local[static_cast<size_t>(thread)].begin(),
              local[static_cast<size_t>(thread)].end(),
              contacts.begin() + static_cast<std::ptrdiff_t>(
                                     offset[static_cast<size_t>(thread)]));
  }
  const int64_t count = static_cast<int64_t>(contacts.size());
  if (count == 0) {
    if (diagnostics != nullptr) {
      diagnostics[27] = 0;
      diagnostics[28] = 0;
      diagnostics[30] = 0;
    }
    return 0;
  }

  // The time-discrete frictionless contact problem is the strictly convex
  // kinetic-energy projection
  //
  //   min 1/2 ||v - v_free||_M^2
  //   subject to gap_i + dt J_i v >= 0.
  //
  // We solve its monotone dual LCP with the dual active-set method.  A newly
  // violated inequality is projected into the nullspace of the current
  // equality set.  The exact energy-minimising step either reaches that
  // inequality or releases the first multiplier that reaches zero.  Thus a
  // returned solution satisfies primal feasibility, non-negative integrated
  // impulses, and complementarity to the requested geometric tolerance.  No
  // compliance, penalty, Baumgarte term, relaxation, or row-order-dependent
  // physical parameter enters the solve.
  //
  // Contact quadrature weights are deliberately absent.  Each row is a
  // geometric inequality and its Lagrange multiplier already has units of
  // integrated impulse.  Sample area affects detection coverage, not physics.
  std::vector<int32_t> parent(static_cast<size_t>(body_count));
  for (int32_t body = 0; body < body_count; ++body)
    parent[static_cast<size_t>(body)] = body;
  auto find_root = [&](int32_t body) {
    int32_t root = body;
    while (parent[static_cast<size_t>(root)] != root)
      root = parent[static_cast<size_t>(root)];
    while (parent[static_cast<size_t>(body)] != body) {
      const int32_t next = parent[static_cast<size_t>(body)];
      parent[static_cast<size_t>(body)] = root;
      body = next;
    }
    return root;
  };
  for (const Contact &contact : contacts) {
    if (contact.b < 0 || !(dyn_inv_mass[contact.b] > Real{0}))
      continue;
    const int32_t first = find_root(contact.a);
    const int32_t second = find_root(contact.b);
    if (first != second)
      parent[static_cast<size_t>(second)] = first;
  }
  for (int32_t body = 0; body < body_count; ++body)
    parent[static_cast<size_t>(body)] = find_root(body);
  std::vector<std::vector<int64_t>> component_rows(
      static_cast<size_t>(body_count));
  for (int64_t row = 0; row < count; ++row) {
    component_rows[static_cast<size_t>(parent[static_cast<size_t>(
                       contacts[static_cast<size_t>(row)].a)])]
        .push_back(row);
  }
  std::vector<int32_t> roots;
  for (int32_t body = 0; body < body_count; ++body) {
    if (!component_rows[static_cast<size_t>(body)].empty()) {
      roots.push_back(body);
    }
  }

  // Keep the complete projection in double precision and round the state only
  // once.  This preserves equal-and-opposite manifold wrench cancellation for
  // float32 simulations without changing the mathematical problem.
  std::vector<double> velocity(static_cast<size_t>(3 * body_count));
  std::vector<double> angular_velocity(static_cast<size_t>(3 * body_count));
#pragma omp parallel for schedule(static)
  for (int64_t value = 0; value < 3 * body_count; ++value) {
    velocity[static_cast<size_t>(value)] = dyn_velocity[value];
    angular_velocity[static_cast<size_t>(value)] = dyn_angular_velocity[value];
  }
  std::vector<double> impulse(static_cast<size_t>(count), 0.0);
  std::vector<int> component_iterations(roots.size(), 0);
  const double velocity_tolerance =
      static_cast<double>(tolerance) / static_cast<double>(dt);
  const double infinity = std::numeric_limits<double>::infinity();

// Dynamic bodies in distinct graph components are disjoint, so each exact
// active-set solve is independent and writes a disjoint velocity subset.
#pragma omp parallel for schedule(dynamic)
  for (int64_t component = 0; component < static_cast<int64_t>(roots.size());
       ++component) {
    const auto &rows = component_rows[static_cast<size_t>(
        roots[static_cast<size_t>(component)])];
    std::vector<int64_t> active;
    std::vector<uint8_t> is_active(rows.size(), uint8_t{0});
    int iterations = 0;
    while (iterations < max_iterations) {
      double maximum_deficit = velocity_tolerance;
      int64_t candidate = -1;
      size_t candidate_local = 0;
      for (size_t local_row = 0; local_row < rows.size(); ++local_row) {
        if (is_active[local_row] != uint8_t{0})
          continue;
        const int64_t row = rows[local_row];
        const Contact &contact = contacts[static_cast<size_t>(row)];
        const double deficit =
            static_cast<double>(contact.target) -
            ContactVelocityDouble(contact, velocity, angular_velocity);
        if (deficit > maximum_deficit) {
          maximum_deficit = deficit;
          candidate = row;
          candidate_local = local_row;
        }
      }
      if (candidate < 0)
        break;

      bool reached_constraint = false;
      while (!reached_constraint) {
        const size_t active_count = active.size();
        std::vector<double> lower(active_count * active_count, 0.0);
        for (size_t i = 0; i < active_count; ++i) {
          for (size_t j = 0; j <= i; ++j) {
            double value = ContactCoupling(
                contacts[static_cast<size_t>(active[i])],
                contacts[static_cast<size_t>(active[j])], dyn_inv_mass, dyn_wI);
            for (size_t k = 0; k < j; ++k) {
              value -=
                  lower[i * active_count + k] * lower[j * active_count + k];
            }
            if (i == j) {
              lower[i * active_count + j] = std::sqrt(value);
            } else {
              lower[i * active_count + j] = value / lower[j * active_count + j];
            }
          }
        }

        std::vector<double> projection(active_count, 0.0);
        std::vector<double> work(active_count, 0.0);
        for (size_t i = 0; i < active_count; ++i) {
          double value = ContactCoupling(
              contacts[static_cast<size_t>(active[i])],
              contacts[static_cast<size_t>(candidate)], dyn_inv_mass, dyn_wI);
          for (size_t j = 0; j < i; ++j) {
            value -= lower[i * active_count + j] * work[j];
          }
          work[i] = value / lower[i * active_count + i];
        }
        for (size_t reverse = active_count; reverse > 0; --reverse) {
          const size_t i = reverse - 1;
          double value = work[i];
          for (size_t j = i + 1; j < active_count; ++j) {
            value -= lower[j * active_count + i] * projection[j];
          }
          projection[i] = value / lower[i * active_count + i];
        }

        const Contact &candidate_contact =
            contacts[static_cast<size_t>(candidate)];
        double nullspace_mass = ContactCoupling(
            candidate_contact, candidate_contact, dyn_inv_mass, dyn_wI);
        for (size_t i = 0; i < active_count; ++i) {
          nullspace_mass -= work[i] * work[i];
        }
        const double scale =
            std::max(1.0, static_cast<double>(candidate_contact.inverse_mass));
        const double rank_tolerance =
            64.0 * std::numeric_limits<double>::epsilon() * scale *
            static_cast<double>(active_count + 1);
        const double current_deficit =
            static_cast<double>(candidate_contact.target) -
            ContactVelocityDouble(candidate_contact, velocity,
                                  angular_velocity);
        const double full_step =
            nullspace_mass > rank_tolerance
                ? std::max(0.0, current_deficit) / nullspace_mass
                : infinity;
        double boundary_step = infinity;
        size_t blocker = active_count;
        for (size_t i = 0; i < active_count; ++i) {
          if (projection[i] > 0.0) {
            const double value =
                impulse[static_cast<size_t>(active[i])] / projection[i];
            if (value < boundary_step) {
              boundary_step = value;
              blocker = i;
            }
          }
        }

        if (!std::isfinite(full_step) && !std::isfinite(boundary_step)) {
          // The active equalities imply this violated inequality, yielding a
          // Farkas certificate that the discrete non-intersection constraints
          // are mutually infeasible.  Record it in the residual diagnostics.
          reached_constraint = true;
          iterations = max_iterations;
          break;
        }
        const bool hits_boundary = boundary_step < full_step;
        const double step = hits_boundary ? boundary_step : full_step;
        impulse[static_cast<size_t>(candidate)] += step;
        ApplyImpulseDouble(candidate_contact, step, dyn_inv_mass, dyn_wI,
                           &velocity, &angular_velocity);
        for (size_t i = 0; i < active_count; ++i) {
          const double change = -step * projection[i];
          impulse[static_cast<size_t>(active[i])] += change;
          ApplyImpulseDouble(contacts[static_cast<size_t>(active[i])], change,
                             dyn_inv_mass, dyn_wI, &velocity,
                             &angular_velocity);
        }

        if (hits_boundary) {
          const auto released =
              std::lower_bound(rows.begin(), rows.end(), active[blocker]);
          is_active[static_cast<size_t>(released - rows.begin())] = uint8_t{0};
          impulse[static_cast<size_t>(active[blocker])] = 0.0;
          active.erase(active.begin() + static_cast<std::ptrdiff_t>(blocker));
        } else {
          // Multipliers which reach zero simultaneously do not belong to the
          // equality set for subsequent steps.
          active.erase(
              std::remove_if(
                  active.begin(), active.end(),
                  [&](int64_t row) {
                    if (impulse[static_cast<size_t>(row)] <= 0.0) {
                      const auto released =
                          std::lower_bound(rows.begin(), rows.end(), row);
                      is_active[static_cast<size_t>(released - rows.begin())] =
                          uint8_t{0};
                      impulse[static_cast<size_t>(row)] = 0.0;
                      return true;
                    }
                    return false;
                  }),
              active.end());
          active.push_back(candidate);
          is_active[candidate_local] = uint8_t{1};
          reached_constraint = true;
        }
      }
      ++iterations;
    }
    component_iterations[static_cast<size_t>(component)] = iterations;
  }

#pragma omp parallel for schedule(static)
  for (int64_t value = 0; value < 3 * body_count; ++value) {
    dyn_velocity[value] =
        static_cast<Real>(velocity[static_cast<size_t>(value)]);
    dyn_angular_velocity[value] =
        static_cast<Real>(angular_velocity[static_cast<size_t>(value)]);
  }
  int iterations = 0;
  for (int value : component_iterations)
    iterations = std::max(iterations, value);

  Real residual = Real{0};
#pragma omp parallel for schedule(static) reduction(max : residual)
  for (int64_t row = 0; row < count; ++row) {
    const Contact &contact = contacts[static_cast<size_t>(row)];
    const double gradient =
        ContactVelocityDouble(contact, velocity, angular_velocity) -
        contact.target;
    const double error =
        static_cast<double>(dt) * (impulse[static_cast<size_t>(row)] > 0.0
                                       ? std::abs(gradient)
                                       : std::max(-gradient, 0.0));
    residual = std::max(residual, static_cast<Real>(error));
  }
  int64_t maximum_row = 0;
  Real maximum_error = Real{-1};
  for (int64_t row = 0; row < count; ++row) {
    const Contact &contact = contacts[static_cast<size_t>(row)];
    const Real gradient =
        ContactVelocity(contact, dyn_velocity, dyn_angular_velocity) -
        contact.target;
    const Real error = dt * (impulse[static_cast<size_t>(row)] > Real{0}
                                 ? std::abs(gradient)
                                 : std::max(-gradient, Real{0}));
    if (error > maximum_error) {
      maximum_error = error;
      maximum_row = row;
    }
  }
  if (diagnostics != nullptr) {
    diagnostics[27] = static_cast<Real>(iterations);
    diagnostics[28] = residual;
    diagnostics[30] = static_cast<Real>(count);
    diagnostics[25] =
        static_cast<Real>(contacts[static_cast<size_t>(maximum_row)].a);
    diagnostics[26] =
        static_cast<Real>(contacts[static_cast<size_t>(maximum_row)].b);
  }
  return iterations;
}

} // namespace hagelslag
