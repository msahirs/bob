#pragma once

// Rigid bodies inside the pressure solve of the divergence_free scheme.
//
// A wall face of a body is a constraint on the fluid and a force on the body:
//
//   (D v)_i   = ... - J_i . U          U = (velocity, angular velocity)
//   F         = -sum_i rho0 V_i kappa_i J_i
//
// with J_i = a (n, r x n), a the strength of the face and r its arm. Applying F
// only after the pressure is known makes the fluid see where the body was
// going, not where it goes. That overshoots when the fluid it has to displace is
// heavier than the body. Solved together, the matrix gains J M^-1 J^T: still
// symmetric and positive semidefinite, and stable for any mass.
//
// A body that touches another body or the container is held by contact forces,
// which the pressure solve does not know. It keeps the explicit treatment.

#include <cstdint>
#include <vector>

#include "hagelslag/solvers/dfsph/_corrected_projection.h"
#include "hagelslag/solvers/sph/_fluid_model.h"

namespace hagelslag {

class BodyCoupling final {
public:
  // Finds the wall faces of all free bodies and their acceleration by gravity
  // and by the reaction forces collected so far.
  void update(const FluidModelView &fluid,
              const CorrectedProjection &projection, const Real *gravity);
  bool empty() const { return faces_.empty(); }

  // Acceleration of every body by gravity and the forces known before the
  // pressure, [bodies, 6].
  const std::vector<Real> &known() const { return known_; }
  // Acceleration of every body by the pressure `multiplier`.
  const std::vector<Real> &response(const Real *multiplier);

  // out_i += factor J_i . motion, for D or, with `plain`, for the density rate.
  void addRate(const std::vector<Real> &motion, Real factor, bool plain,
               Real *out) const;
  // Adds the diagonal of J M^-1 J^T.
  void addDiagonal(Real *out);

private:
  struct Face {
    std::int64_t particle, body;
    Real weight;      // rho0 V_i
    Real plain_ratio; // strength in the density rate, relative to D
    Real row[6];      // J_i
  };
  void applyInverseMass(std::int64_t body, const Real *force, Real *out) const;

  FluidModelView fluid_;
  std::vector<Face> faces_;
  std::vector<Real> known_, force_, response_;
};

} // namespace hagelslag
