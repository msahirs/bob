// The "divergence_free" scheme: one exact discrete projection per step.
//
// Velocities live at half steps, positions at full steps (leapfrog). One step
// collects the whole impulse K acting at x^n, where a holds gravity and
// viscosity and kappa = p / rho0:
//
//   K         = dt (a - G kappa)
//   v^n       = v^{n-1/2} + theta K,   D v^n = 0        projection
//   v^{n+1/2} = v^{n-1/2} + K
//   x^{n+1}   = x^n + dt v^{n+1/2} + delta              delta holds the density
//
// The projected velocity v^n is a weighted average of the two half steps. For
// theta = 1/2 pressure does exactly zero work over the step,
//   |v^{n+1/2}|^2 - |v^{n-1/2}|^2 = 2 K.v^n,   (G kappa).v^n = -kappa.D v^n = 0,
// and the scheme is second order and time reversible; viscosity becomes
// Crank-Nicolson. The pressure of a closed domain then has an undamped
// two-step oscillation, which a slightly larger theta removes. With a free
// surface theta = 1: contact with the wall and between colliding fluid parts
// is an inelastic impact, and any theta < 1 would return part of the impulse
// as a bounce. In all cases K = 0 for a fluid at rest, so nothing drifts.
//
// D and G are the adjoint pair of _corrected_projection.h: kernel-corrected with
// a free surface, face areas in a domain enclosed by walls.
// The matrix D D^T is symmetric positive semidefinite, so
//   - the projection is orthogonal: it cannot add kinetic energy;
//   - pressure conserves linear and angular momentum;
//   - the system can be solved with preconditioned conjugate gradients.
//
// Free rigid bodies are part of the projection, see _body_coupling.h.
//
// The density constraint moves positions only. Its potential never touches the
// velocity, so kappa alone is the physical pressure, p = rho0 kappa.
//
// With a free surface both constraints are unilateral (kappa, q >= 0), a
// bound-constrained quadratic program solved with MPRGP (Dostal & Schoeberl,
// 2005). Without bounds the same iteration is plain Jacobi-preconditioned CG.

#include "hagelslag/solvers/dfsph/_time_step_dfsph.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/boundaries/_boundary_model.h"
#include "hagelslag/sim/_simulation.h"
#include "hagelslag/solvers/sph/_kernels.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Accepted error of the pressure acceleration relative to itself. Three times
// less changes neither the cavity profiles nor a Taylor-Green vortex. Neither
// the conservation of momentum nor that of energy depends on it.
constexpr double kVelocityError = 0.1;
// Errors that move a particle less than this fraction of h per step are left.
constexpr double kNegligibleTravel = 1.0e-7;
constexpr Real kPositionCompliance = Real{1.0e-2};

struct SolveResult {
  std::int64_t iterations = 0;
  Real mean_error = Real{0};
};

class MultiplierSolver {
public:
  // `compliance` adds that multiple of the diagonal to the matrix. `floating`:
  // a constant is a null mode, see removeConstant().
  MultiplierSolver(const FluidModelView &fluid,
                   const CorrectedProjection::Operator &matrix, Real *stress,
                   Real *acceleration, DivergenceFreeWorkspace &work,
                   Real compliance = Real{0}, bool floating = false,
                   double negligible_acceleration = 0.0,
                   BodyCoupling *bodies = nullptr,
                   CoarsePressure *coarse = nullptr)
      : fluid_(fluid), matrix_(matrix), stress_(stress),
        acceleration_(acceleration), work_(work), compliance_(compliance),
        floating_(floating),
        bodies_(bodies != nullptr && !bodies->empty() ? bodies : nullptr),
        coarse_(coarse), count_(fluid.active_count) {
#pragma omp parallel for schedule(static) reduction(+ : negligible_energy_)
    for (std::int64_t i = 0; i < count_; ++i)
      negligible_energy_ += fluid.volumes[i] * negligible_acceleration *
                            negligible_acceleration;
    // Without neighbours or wall there is nothing to constrain.
    const Real smallest =
        Real{1.0e-6} / (fluid.support_radius * fluid.support_radius);
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid_.neighborhood, count_);
      for (std::int64_t i = range.begin; i < range.end; ++i)
        work_.scale[i] = matrix_.diagonal(i);
    }
    if (bodies_ != nullptr)
      bodies_->addDiagonal(work_.scale.data());
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      work_.scale[i] = work_.scale[i] > smallest
                           ? Real{1} / std::sqrt(work_.scale[i])
                           : Real{0};
  }

  // Finds x with M x >= b, x >= 0 and complementarity (bounded), or M x = b.
  // The reported error is the mean projected residual of M x - b. Iterates until
  // that is below `tolerance` and the acceleration D^T x has a relative error
  // below `velocity_error` (0: any). The residual alone is not enough: water at
  // rest violates the constraint in its bottom row only, so a small residual can
  // leave a good part of the weight of the whole column unsupported.
  SolveResult solve(const Real *b, Real *x, bool bounded, Real tolerance,
                    double velocity_error,
                    std::int64_t minimum_iterations,
                    std::int64_t maximum_iterations, Real &largest_eigenvalue) {
    Real *y = work_.y.data();
    Real *g = work_.gradient.data();
    Real *p = work_.direction.data();
    Real *q = work_.product.data();
    Real *d = work_.scratch.data();
    const Real *s = work_.scale.data();

    if (!(largest_eigenvalue > Real{0}))
      largest_eigenvalue = estimateLargestEigenvalue();

#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i) {
      y[i] = s[i] > Real{0} ? x[i] / s[i] : Real{0};
      if (bounded)
        y[i] = std::max(y[i], Real{0});
    }
    refreshGradient(b);
    if (coarse_ != nullptr && coarse_->outdated(fluid_)) {
      // The part under pressure, as far as it is known from the last step.
      const bool known = dot(y, y) > 0.0;
#pragma omp parallel for schedule(static)
      for (std::int64_t i = 0; i < count_; ++i)
        work_.free[i] = s[i] > Real{0} && (!known || y[i] > Real{0});
      coarse_->update(fluid_, matrix_, work_.free.data());
    }
    searchDirection(bounded, p);
    // Estimate of the squared error of the acceleration. With the coarse level
    // the preconditioner P is close to M^-1 at every wavelength, so r.P r
    // measures r.M^-1 r up to a factor that does not depend on the resolution.
    // Without it a small residual can hide a large error in smooth modes; there
    // the last few reductions, alpha g.p each, estimate what is left (Hestenes &
    // Stiefel, 1952).
    double remaining = dot(g, p);
    double recent[3];
    std::fill_n(recent, 3, std::numeric_limits<double>::max());

    SolveResult result;
    while (true) {
      const Real step_bound = Real{1.8} / largest_eigenvalue;
      // Proportioning test: is the violation on the active set larger than
      // what is left to do on the free set?
      double chopped = 0.0, reduced = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : chopped, reduced)
      for (std::int64_t i = 0; i < count_; ++i) {
        if (s[i] <= Real{0})
          continue;
        const double weight = fluid_.volumes[i];
        if (!bounded) {
          reduced += weight * g[i] * g[i];
        } else if (y[i] > Real{0}) {
          reduced += weight * std::min(y[i] / step_bound, g[i]) * g[i];
        } else {
          const Real violation = std::min(g[i], Real{0});
          chopped += weight * violation * violation;
        }
      }
      const double error = coarse_ != nullptr
                               ? remaining + chopped
                               : std::max({recent[0], recent[1], recent[2]});
      result.mean_error = measureError(bounded);
      if (result.iterations >= maximum_iterations ||
          (result.iterations >= minimum_iterations &&
           result.mean_error <= tolerance &&
           (!(velocity_error > 0.0) ||
            error <=
                std::max(velocity_error * velocity_error * energy(b),
                         negligible_energy_))))
        break;

      if (chopped <= reduced) {
        apply(p, q);
        const double curvature = dot(p, q);
        const double norm = dot(p, p);
        if (!(curvature > 0.0) || !(norm > 0.0))
          break;
        largest_eigenvalue = std::max(largest_eigenvalue,
                                      static_cast<Real>(curvature / norm));
        const double slope = dot(g, p);
        const Real alpha = static_cast<Real>(slope / curvature);
        recent[result.iterations % 3] = slope * alpha;
        Real feasible = std::numeric_limits<Real>::max();
        if (bounded) {
#pragma omp parallel for schedule(static) reduction(min : feasible)
          for (std::int64_t i = 0; i < count_; ++i) {
            if (p[i] > Real{0})
              feasible = std::min(feasible, y[i] / p[i]);
          }
        }
        if (alpha <= feasible) {
          update(alpha, p, q, bounded);
          searchDirection(bounded, d);
          remaining = dot(g, d);
          const Real gamma = static_cast<Real>(dot(d, q) / curvature);
#pragma omp parallel for schedule(static)
          for (std::int64_t i = 0; i < count_; ++i)
            p[i] = d[i] - gamma * p[i];
        } else {
          // Expansion: go to the boundary of the feasible set, then take one
          // projected gradient step to move the active set.
          update(feasible, p, q, bounded);
          freeGradient(bounded, d);
#pragma omp parallel for schedule(static)
          for (std::int64_t i = 0; i < count_; ++i)
            y[i] = std::max(y[i] - step_bound * d[i], Real{0});
          refreshGradient(b);
          searchDirection(bounded, p);
          remaining = dot(g, p);
        }
      } else {
        // Release constraints that the gradient pulls off the bound.
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < count_; ++i)
          d[i] = y[i] > Real{0} ? Real{0} : std::min(g[i], Real{0});
        apply(d, q);
        const double curvature = dot(d, q);
        if (!(curvature > 0.0))
          break;
        update(static_cast<Real>(dot(g, d) / curvature), d, q, bounded);
        searchDirection(bounded, p);
        remaining = dot(g, p);
      }
      ++result.iterations;
    }

    if (coarse_ != nullptr)
      coarse_->report(result.iterations);

    // The projected velocity satisfies D v = dt (M x - b), so the pressure does
    // the work dt^2 x.(b - M x) in a step. Take the multiple of x for which that
    // is zero. Then the pressure neither adds nor removes energy, however early
    // the iteration ended; the multiple is one for the exact solution.
    const double stiffness = energy(b);
    const Real multiple = static_cast<Real>(
        stiffness > 0.0 ? std::max(load(b) / stiffness, 0.0) : 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      x[i] = multiple * s[i] * y[i];
    return result;
  }

private:
  // out = S M S in, with S = diag(M)^{-1/2} and M = D D^T.
  void apply(const Real *in, Real *out) {
    Real *multiplier = work_.multiplier.data();
    const Real *s = work_.scale.data();
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid_.neighborhood, count_);
      for (std::int64_t i = range.begin; i < range.end; ++i) {
        multiplier[i] = s[i] * in[i];
        matrix_.prepare(multiplier, i, stress_);
      }
#pragma omp barrier
      for (std::int64_t i = range.begin; i < range.end; ++i)
        matrix_.acceleration(multiplier, stress_, i, acceleration_);
#pragma omp barrier
      for (std::int64_t i = range.begin; i < range.end; ++i)
        out[i] = s[i] * matrix_.divergence(acceleration_, i, true) +
                 compliance_ * in[i];
    }
    if (bodies_ != nullptr) {
      Real *rate = work_.body_rate.data();
#pragma omp parallel for schedule(static)
      for (std::int64_t i = 0; i < count_; ++i)
        rate[i] = Real{0};
      bodies_->addRate(bodies_->response(multiplier), Real{-1}, false, rate);
#pragma omp parallel for schedule(static)
      for (std::int64_t i = 0; i < count_; ++i)
        out[i] += s[i] * rate[i];
    }
    removeConstant(out);
  }

  // Between walls the pressure is defined up to a constant only. Removing that
  // mode keeps the solver from chasing the small rest that the face areas
  // leave of it.
  void removeConstant(Real *value) const {
    if (!floating_)
      return;
    double projection = 0.0, norm = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : projection, norm)
    for (std::int64_t i = 0; i < count_; ++i) {
      if (work_.scale[i] <= Real{0})
        continue;
      const double mode = 1.0 / work_.scale[i];
      projection += fluid_.volumes[i] * mode * value[i];
      norm += fluid_.volumes[i] * mode * mode;
    }
    const Real factor = static_cast<Real>(norm > 0.0 ? projection / norm : 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      if (work_.scale[i] > Real{0})
        value[i] -= factor / work_.scale[i];
  }

  double dot(const Real *a, const Real *b) const {
    double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
    for (std::int64_t i = 0; i < count_; ++i)
      sum += static_cast<double>(fluid_.volumes[i]) * a[i] * b[i];
    return sum;
  }

  // |D^T x|^2, from the gradient M x - b.
  double energy(const Real *b) const {
    double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
    for (std::int64_t i = 0; i < count_; ++i)
      sum += static_cast<double>(fluid_.volumes[i]) * work_.y[i] *
             (work_.gradient[i] + work_.scale[i] * b[i]);
    return sum;
  }

  // b.x
  double load(const Real *b) const {
    double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
    for (std::int64_t i = 0; i < count_; ++i)
      sum += static_cast<double>(fluid_.volumes[i]) * work_.y[i] *
             work_.scale[i] * b[i];
    return sum;
  }

  Real estimateLargestEigenvalue() {
    Real *v = work_.direction.data();
    Real *w = work_.product.data();
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      // Deterministic, rough start vector with energy at high wavenumbers.
      v[i] = static_cast<Real>((i * 2654435761u) % 1000u) / Real{500} - Real{1};
    double eigenvalue = 1.0;
    for (int iteration = 0; iteration < 12; ++iteration) {
      const double norm = std::sqrt(dot(v, v));
      if (!(norm > 0.0))
        break;
      const Real inverse = static_cast<Real>(1.0 / norm);
#pragma omp parallel for schedule(static)
      for (std::int64_t i = 0; i < count_; ++i)
        v[i] *= inverse;
      apply(v, w);
      eigenvalue = std::sqrt(dot(w, w));
#pragma omp parallel for schedule(static)
      for (std::int64_t i = 0; i < count_; ++i)
        v[i] = w[i];
    }
    return static_cast<Real>(1.1 * std::max(eigenvalue, 1.0));
  }

  void refreshGradient(const Real *b) {
    apply(work_.y.data(), work_.gradient.data());
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      work_.gradient[i] -= work_.scale[i] * b[i];
    removeConstant(work_.gradient.data());
  }

  void freeGradient(bool bounded, Real *out) const {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i) {
      const bool free = work_.scale[i] > Real{0} &&
                        (!bounded || work_.y[i] > Real{0});
      out[i] = free ? work_.gradient[i] : Real{0};
    }
  }

  // The preconditioned free gradient.
  void searchDirection(bool bounded, Real *out) {
    freeGradient(bounded, out);
    if (coarse_ == nullptr)
      return;
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i)
      work_.free[i] =
          work_.scale[i] > Real{0} && (!bounded || work_.y[i] > Real{0});
    coarse_->add(fluid_, work_.scale.data(), work_.free.data(),
                 work_.gradient.data(), out);
  }

  void update(Real alpha, const Real *direction, const Real *product,
              bool bounded) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count_; ++i) {
      Real next = work_.y[i] - alpha * direction[i];
      // Round-off must not leave the feasible set, or a hair above zero keep a
      // constraint nominally free.
      if (bounded && next <= Real{16} * std::numeric_limits<Real>::epsilon() *
                                 std::fabs(work_.y[i]))
        next = Real{0};
      work_.y[i] = next;
      work_.gradient[i] -= alpha * product[i];
    }
  }

  Real measureError(bool bounded) const {
    double sum = 0.0;
    std::int64_t active = 0;
#pragma omp parallel for schedule(static) reduction(+ : sum, active)
    for (std::int64_t i = 0; i < count_; ++i) {
      if (!fluid_.active[i])
        continue;
      ++active;
      if (work_.scale[i] <= Real{0})
        continue;
      Real violation = work_.gradient[i] / work_.scale[i];
      if (bounded && work_.y[i] <= Real{0})
        violation = std::min(violation, Real{0});
      sum += std::fabs(violation);
    }
    return static_cast<Real>(sum / std::max<std::int64_t>(active, 1));
  }

  const FluidModelView &fluid_;
  CorrectedProjection::Operator matrix_;
  Real *stress_;
  Real *acceleration_;
  DivergenceFreeWorkspace &work_;
  Real compliance_;
  bool floating_;
  double negligible_energy_ = 0.0;
  BodyCoupling *bodies_;
  CoarsePressure *coarse_;
  std::int64_t count_;
};

// out = D^T multiplier, the acceleration of a pressure rho0 * multiplier.
void evaluateAcceleration(const FluidModelView &fluid,
                          const CorrectedProjection::Operator &matrix,
                          const Real *multiplier, Real *stress, Real *out) {
#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, fluid.active_count);
    for (std::int64_t i = range.begin; i < range.end; ++i)
      matrix.prepare(multiplier, i, stress);
#pragma omp barrier
    for (std::int64_t i = range.begin; i < range.end; ++i)
      matrix.acceleration(multiplier, stress, i, out);
  }
}

// sum_j W(x_j) over a square or cubic lattice of spacing d. Times the particle
// volume this is the density (over rho0) of the undisturbed fluid as the
// kernel measures it: 1.0009 in 2D and 0.99997 in 3D for h = 2d.
Real latticeKernelSum(Real d, Real h, bool simulation_2d) {
  const int reach = static_cast<int>(std::ceil(h / d));
  double sum = 0.0;
  for (int x = -reach; x <= reach; ++x)
    for (int y = -reach; y <= reach; ++y)
      for (int z = simulation_2d ? 0 : -reach; z <= (simulation_2d ? 0 : reach);
           ++z) {
        const Real r = d * std::sqrt(static_cast<Real>(x * x + y * y + z * z));
        if (r < h)
          sum += CubicKernel::W(r, h, simulation_2d);
      }
  return static_cast<Real>(sum);
}

} // namespace

void TimeStepDFSPH::stepDivergenceFree() {
  FluidModel &model = simulation_.fluidModel();
  BoundaryModel &boundary_model = simulation_.boundaryModel();
  const SimulationParameters &parameters = simulation_.parameters();
  const std::int64_t count = model.activeParticleCount();
  const Real dt = simulation_.timeStepSize();
  std::vector<Real> &diagnostics = simulation_data_.diagnostics();
  DivergenceFreeWorkspace &work = simulation_data_.divergenceFreeWorkspace();
  const bool bounded = parameters_.free_surface;
  const Real theta = bounded ? Real{1} : parameters_.projection_theta;
  Real *velocities = model.velocities();
  Real *impulse = model.accelerations();
  Real *acceleration = simulation_data_.view().pressure_acceleration;

  // 1. Physical forces. Viscosity is implicit in v^n: solved over theta dt.
  const double forces_start = omp_get_wtime();
  boundary_model.updateNoSlipVelocities(simulation_.fluidModelView());
  FluidModelView fluid = simulation_.fluidModelView();
  work.projection.update(fluid, !bounded);
  fluid.wall_hydrostatic_term = false; // added below, consistent with G
  // Between walls gravity only adds the hydrostatic pressure g.x, so it is
  // taken out of the balance and added to the pressure below. A fluid at rest
  // then stays at rest exactly; as a separate force it would have to cancel
  // against a discrete gradient.
  SimulationParameters forces = parameters;
  if (!bounded)
    std::fill_n(forces.gravity, 3, Real{0});
  computeNonPressureForces(fluid, forces, theta * dt, velocities,
                           simulation_.vorticityState(),
                           simulation_.viscosityState(), impulse,
                           diagnostics.data());
  work.projection.addWallHydrostaticPressure(fluid, parameters.gravity,
                                             bounded ? impulse : nullptr);
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < 3 * count; ++k) {
    impulse[k] *= dt;
    velocities[k] += theta * impulse[k];
  }
  diagnostics[15] = static_cast<Real>(omp_get_wtime() - forces_start);

  // 2. Projection: D v^n = 0, or >= 0 with a free surface.
  const double projection_start = omp_get_wtime();
  const CorrectedProjection::Operator corrected =
      work.projection.exact(fluid);
  Real *stress = work.projection.stress();
  const Real theta_dt = theta * dt;
#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i)
      work.source[i] = -corrected.divergence(velocities, i, false) / theta_dt;
  }
  Real *kappa = simulation_data_.pressureMultipliers().data();
  const auto addHydrostatic = [&](Real sign, Real *out) {
    const Real *x = model.positions();
    const Real *g = parameters.gravity;
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i)
      out[i] += sign * (g[0] * x[3 * i] + g[1] * x[3 * i + 1] +
                        (simulation_.is2D() ? Real{0} : g[2] * x[3 * i + 2]));
  };
  if (!parameters_.divergence_warmstart)
    std::fill_n(kappa, count, Real{0});
  else if (work.hydrostatic)
    addHydrostatic(Real{-1}, kappa);
  if (!bounded) {
    std::fill_n(work.potential.data(), count, Real{0});
    addHydrostatic(Real{1}, work.potential.data());
    work.projection.addBodyReaction(fluid, work.potential.data());
  }
  work.bodies.update(fluid, work.projection, parameters.gravity);
  if (!work.bodies.empty())
    work.bodies.addRate(work.bodies.known(), Real{1}, false,
                        work.source.data());
  MultiplierSolver velocity_solver(fluid, corrected, stress, acceleration,
                                   work, Real{0}, !bounded,
                                   kNegligibleTravel *
                                       parameters.support_radius / (dt * dt),
                                   &work.bodies, bounded ? &work.coarse : nullptr);
  // The tolerance bounds the relative volume change per step, dt |D v|.
  const Real inverse_dt2 = Real{1} / (dt * dt);
  const SolveResult velocity_result = velocity_solver.solve(
      work.source.data(), kappa, bounded,
      parameters_.maximum_divergence_error_percent * Real{0.01} * inverse_dt2 /
          theta,
      kVelocityError,
      parameters_.minimum_divergence_iterations,
      parameters_.maximum_divergence_iterations, work.velocity_eigenvalue);
  evaluateAcceleration(fluid, corrected, kappa, stress, acceleration);
  work.projection.addBodyReaction(fluid, kappa);
  std::vector<Real> body_change;
  if (!work.bodies.empty()) {
    body_change = work.bodies.response(kappa);
    for (std::size_t k = 0; k < body_change.size(); ++k)
      body_change[k] += work.bodies.known()[k];
  }
  work.hydrostatic = !bounded;
  if (work.hydrostatic)
    addHydrostatic(Real{1}, kappa);
  boundary_model.accumulateFluidReaction();
  // v^{n+1/2} = v^n + (1 - theta) K
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < 3 * count; ++k) {
    velocities[k] += dt * acceleration[k] + (Real{1} - theta) * impulse[k];
    impulse[k] = Real{0};
  }
  diagnostics[4] = static_cast<Real>(velocity_result.iterations);
  // As a density rate, like the dfsph scheme reports it.
  diagnostics[5] = velocity_result.mean_error * theta_dt * model.restDensity();
  diagnostics[14] = static_cast<Real>(omp_get_wtime() - projection_start);

  Real next_time_step = dt;
  updateTimeStepSizeCFL(
      velocities, impulse, model.active(), count,
      std::max(boundary_model.maximumPointVelocitySquared(),
               gravitySpeedSquared()),
      dt, parameters, &next_time_step, diagnostics.data());
  motion_since_sort_ += diagnostics[7] * dt;

  // 3. Density constraint, as a displacement only. The plain gradient is the
  // derivative of the density sum.
  const double density_start = omp_get_wtime();
  const CorrectedProjection::Operator plain = work.projection.plain(fluid);
  const Real lattice_sum =
      parameters.particle_diameter > Real{0}
          ? latticeKernelSum(parameters.particle_diameter,
                             parameters.support_radius, simulation_.is2D())
          : Real{0};
#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      const Real target =
          lattice_sum > Real{0} ? lattice_sum * model.volumes()[i] : Real{1};
      work.source[i] =
          (model.densities()[i] / model.restDensity() - target -
           dt * plain.divergence(velocities, i, false)) *
          inverse_dt2;
    }
  }
  // dt^2 J . (change of the body velocity / dt), in the units of the source.
  if (!work.bodies.empty())
    work.bodies.addRate(body_change, Real{1}, true, work.source.data());
  // Stored as q dt^2 (a length squared) so it survives a change of time step.
  Real *stored = simulation_data_.divergenceMultipliers().data();
  Real *potential = work.potential.data();
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    potential[i] = parameters_.pressure_warmstart ? stored[i] * inverse_dt2
                                                  : Real{0};
  }
  // Without a free surface the density cannot be met exactly: moving particles
  // in a full box does not change its volume, and some arrangements have no
  // displacement that evens out their density. The compliance makes it a
  // least-squares problem, 1/2 |rho error|^2 / compliance + 1/2 |delta|^2, so
  // such modes relax over several steps instead of producing large jumps.
  MultiplierSolver position_solver(fluid, plain, stress, acceleration, work,
                                   bounded ? Real{0} : kPositionCompliance);
  const SolveResult position_result = position_solver.solve(
      work.source.data(), potential, bounded,
      parameters_.maximum_density_error_percent * Real{0.01} * inverse_dt2,
      0.0,
      parameters_.minimum_pressure_iterations,
      parameters_.maximum_pressure_iterations, work.position_eigenvalue);
  diagnostics[8] = static_cast<Real>(position_result.iterations);
  diagnostics[9] =
      position_result.mean_error * dt * dt * model.restDensity();

  // 4. Move. No particle may come closer to a wall than its radius. The
  // displacement carries no momentum, so it has no reaction on bodies.
  Real *positions = model.positions();
  work.travel.resize(3 * static_cast<std::size_t>(count));
  Real *travel = work.travel.data();
  evaluateAcceleration(fluid, plain, potential, stress, acceleration);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    for (int c = 0; c < 3; ++c)
      travel[3 * i + c] = velocities[3 * i + c] + dt * acceleration[3 * i + c];
    stored[i] = potential[i] * dt * dt;
  }
  FluidModelView kinematic = fluid;
  kinematic.body_force = nullptr;
  // Free bodies move with the velocity they have at the end of the step.
  if (!body_change.empty())
    boundary_model.addBodyVelocities(body_change.data(), dt);
  boundary_model.limitWallApproach(kinematic, dt, travel);
  // In a closed domain the displacement only rearranges particles within the
  // flow, so each one takes the velocity of the fluid at its new place,
  // v += (grad v) delta. At a free surface the displacement closes real
  // compression, where the velocity gradient is one-sided, and is left out.
  if (!bounded) {
    Real *change = acceleration;
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
      Real shift[3];
      for (int c = 0; c < 3; ++c)
        shift[c] = dt * (travel[3 * i + c] - velocities[3 * i + c]);
      work.projection.velocityChange(fluid, velocities, i, shift,
                                     change + 3 * i);
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k)
      velocities[k] += change[k];
  } else {
    // Water that hits a wall is stopped by it, an inelastic contact. Between
    // walls nothing hits: there the wall is part of D v = 0 already, and a
    // change of the projected velocity would only undo it and cost energy.
    boundary_model.limitWallApproach(fluid, dt, velocities);
  }
  if (!body_change.empty())
    boundary_model.addBodyVelocities(body_change.data(), -dt);
  boundary_model.accumulateFluidReaction();
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (!model.active()[i])
      continue;
    for (int c = 0; c < 3; ++c) {
      if (simulation_.is2D() && c == 2) {
        positions[3 * i + c] = Real{0};
        velocities[3 * i + c] = Real{0};
        continue;
      }
      positions[3 * i + c] += dt * travel[3 * i + c];
    }
  }
  diagnostics[17] = static_cast<Real>(omp_get_wtime() - density_start);
  diagnostics[10] = static_cast<Real>(count);

  boundary_model.integrateRigidBodies(
      dt, parameters.gravity, parameters.boundary_contact_tolerance,
      static_cast<int>(parameters.maximum_boundary_contact_iterations),
      diagnostics.data());
  simulation_.setTimeStepSize(next_time_step);
}

} // namespace hagelslag
