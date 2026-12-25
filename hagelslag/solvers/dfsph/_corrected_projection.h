#pragma once

// Divergence and pressure-gradient pair of the divergence_free scheme.
//
//   (D v)_i = sum_j V_j (v_j - v_i) . L_i grad W_ij   + walls
//   (G p)_i = sum_j V_j (p_i L_i + p_j L_j) grad W_ij + walls   = -D^T p
//   L_i     = [ sum_j V_j (x_j - x_i) (x) grad W_ij   + walls ]^-1
//
// With L = 1 this is the usual SPH pair. Its divergence is not zero for a
// divergence-free linear velocity field as soon as particles are disordered,
// so projecting onto D v = 0 removes real motion: a Taylor-Green vortex loses
// most of its energy within one turnover. With L the divergence of every
// linear field is exact. L_i is symmetric because grad W is parallel to x_ij.
//
// G is defined as the negative adjoint of D, which gives the conservation laws
// exactly, whatever the particle arrangement:
//   - linear momentum: D vanishes on translations;
//   - angular momentum: D vanishes on rotations, which are linear fields;
//   - energy: pressure does no work on D v = 0.
//
// That gradient is not exact for a constant pressure: on disordered particles
// sum_j V_j (L_i + L_j) grad W_ij is a small vector, but it is multiplied by
// p / h. It stirs velocity noise of size u' ~ h, whose viscous dissipation,
// nu u'^2 / h^2, does not vanish under refinement. A fluid enclosed by walls
// therefore uses the virtual face areas of _face_areas.h:
//
//   (D v)_i = 1/V_i [ sum_j A_ij . (v_j - v_i) / 2
//                     + sum_f a_f n_f . (v_i - v_wall) ]
//   (G p)_i = 1/V_i [ sum_j A_ij (p_i + p_j) / 2 - p_i sum_f a_f n_f ] = -D^T p
//
// D still vanishes on translations and rotations, and pressure forces between
// particles are pairwise opposite, both to round-off. Because the areas around
// every particle close, G now also vanishes for a constant pressure and
// sum_i V_i (D v)_i = 0 for any velocity, which conserves the total volume.
// These two hold as well as the areas are solved for.
//
// A wall face is the fluid mirrored at the wall: the normal velocity relative
// to the wall changes sign. The pressure force of a wall is along its normal.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "hagelslag/solvers/dfsph/_face_areas.h"
#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_linear_gradient.h"

namespace hagelslag {

class CorrectedProjection final {
public:
  // Computes the operators for the current neighbourhood and wall faces.
  // `enclosed`: walls all around and no free surface, so the face areas exist.
  void update(const FluidModelView &fluid, bool enclosed);
  // Call after the particles were reordered.
  void reorder(const std::vector<int> &new_to_old) {
    areas_.reorder(new_to_old);
  }

  // One operator: one of the pairs above, or the plain pair (L = 1), whose
  // D is the rate of change of the density sum.
  struct Operator {
    const FluidModelView *fluid = nullptr;
    const Real *correction = nullptr; // [n, 6] xx yy zz xy xz yz, or null
    const Real *wall = nullptr;       // [n, 3] divergence per unit velocity
    const Real *wall_motion = nullptr; // [n]   the same for the moving wall
    const Real *gradient_sum = nullptr; // [n, 3] sum_j V_j grad W_ij
    const Real *edge_scale = nullptr;   // V_j W'(r) / r per fluid edge
    const Real *stored_diagonal = nullptr; // [n]
    const Real *edge_area = nullptr;    // [edges, 3] A_ij, replaces all but
    const Real *own_area = nullptr;     // [n, 3]     wall_motion when set

    // -(G p)_i = (D^T p)_i. `stress` holds p_i L_i and is filled by prepare().
    void acceleration(const Real *multiplier, const Real *stress,
                      std::int64_t i, Real *out) const;
    void prepare(const Real *multiplier, std::int64_t i, Real *stress) const;
    // Acceleration of element i by a unit multiplier of its own, and of its
    // neighbour j across `edge`. Not for face areas.
    void ownResponse(std::int64_t i, Real *out) const {
      const Real *g = gradient_sum + 3 * i;
      Real own[3] = {g[0], g[1], g[2]};
      if (correction != nullptr)
        multiplySymmetric(correction + 6 * i, g, own);
      for (int c = 0; c < 3; ++c)
        out[c] = wall[3 * i + c] - own[c];
    }
    void neighborResponse(std::int64_t i, std::int64_t j, std::int64_t edge,
                          Real *out) const {
      Real g[3];
      for (int c = 0; c < 3; ++c)
        g[c] = edge_scale[edge] *
               (fluid->positions[3 * j + c] - fluid->positions[3 * i + c]);
      if (correction != nullptr)
        multiplySymmetric(correction + 6 * j, g, out);
      else
        std::copy_n(g, 3, out);
    }
    // (D v)_i; without the wall motion when `linear`.
    Real divergence(const Real *velocities, std::int64_t i, bool linear) const;
    // Diagonal of D D^T, the matrix of the projection.
    Real diagonal(std::int64_t i) const;
  };

  // The pair of the velocity projection.
  Operator exact(const FluidModelView &fluid) const {
    if (enclosed_) {
      Operator result;
      result.fluid = &fluid;
      result.wall_motion = corrected_wall_motion_.data();
      result.edge_area = areas_.edges();
      result.own_area = areas_.own();
      return result;
    }
    return {&fluid, correction_.data(), corrected_wall_.data(),
            corrected_wall_motion_.data(), gradient_sum_.data(), edge_scale_,
            corrected_diagonal_.data()};
  }
  Operator plain(const FluidModelView &fluid) const {
    return {&fluid, nullptr, plain_wall_.data(), plain_wall_motion_.data(),
            gradient_sum_.data(), edge_scale_, plain_diagonal_.data()};
  }
  // The velocity gradient whose trace is the divergence of the exact pair.
  LinearGradient linearGradient() const {
    if (enclosed_)
      return {areas_.edges(), areas_.walls(), nullptr};
    return {nullptr, nullptr, correction_.data()};
  }
  Real *stress() { return stress_.data(); }

  // The mirrored fluid behind a wall is deeper (or shallower) by twice the wall
  // distance: p_wall = p_i + rho0 g . (x_wall - x_i) (Adami et al. 2012, Eq.
  // 27). This adds the acceleration of the second part, and its reaction on
  // moving bodies. Null `accelerations`: the reaction only.
  void addWallHydrostaticPressure(const FluidModelView &fluid,
                                  const Real *gravity,
                                  Real *accelerations) const;

  // out = (grad v)_i . displacement, exact for linear velocity fields.
  void velocityChange(const FluidModelView &fluid, const Real *velocities,
                      std::int64_t i, const Real *displacement,
                      Real *out) const;

  // Reaction of the wall pressure on dynamic bodies.
  void addBodyReaction(const FluidModelView &fluid,
                       const Real *multiplier) const;

  // Pressure force of a wall face per unit multiplier, for particle i.
  Real wallStrength(const FluidModelView &fluid, std::int64_t i,
                    std::int64_t face) const;
  // The same for the plain pair.
  static Real plainWallStrength(const FluidModelView &fluid,
                                std::int64_t face);

private:
  FaceAreas areas_;
  bool enclosed_ = false;
  std::vector<Real> correction_, stress_, gradient_sum_, edge_scale_storage_;
  const Real *edge_scale_ = nullptr;
  std::vector<Real> corrected_wall_, corrected_wall_motion_;
  std::vector<Real> plain_wall_, plain_wall_motion_;
  std::vector<Real> corrected_diagonal_, plain_diagonal_;
};

} // namespace hagelslag
