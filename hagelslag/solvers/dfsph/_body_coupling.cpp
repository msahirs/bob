#include "hagelslag/solvers/dfsph/_body_coupling.h"

#include <algorithm>

#include "hagelslag/boundaries/_wall_face.h"

namespace hagelslag {

void BodyCoupling::update(const FluidModelView &fluid,
                          const CorrectedProjection &projection,
                          const Real *gravity) {
  fluid_ = fluid;
  faces_.clear();
  if (fluid.body_force == nullptr || fluid.body_held == nullptr)
    return;
  const auto isFree = [&](std::int64_t body) {
    return fluid.body_dynamic[body] && !fluid.body_held[body];
  };
  for (std::int64_t i = 0; i < fluid.active_count; ++i) {
    for (std::int64_t f = fluid.wall_face_offsets[i];
         f < fluid.wall_face_offsets[i + 1]; ++f) {
      const WallFace &wall = fluid.wall_faces[f];
      const Real strength = projection.wallStrength(fluid, i, f);
      if (!isFree(wall.body) || !(strength != Real{0}))
        continue;
      Face face;
      face.particle = i;
      face.body = wall.body;
      face.weight = fluid.density0 * fluid.volumes[i];
      face.plain_ratio =
          CorrectedProjection::plainWallStrength(fluid, f) / strength;
      Real arm[3];
      for (int c = 0; c < 3; ++c)
        arm[c] = fluid.positions[3 * i + c] - wall.distance * wall.normal[c] -
                 fluid.body_position[3 * wall.body + c];
      for (int c = 0; c < 3; ++c) {
        const int a = (c + 1) % 3, b = (c + 2) % 3;
        face.row[c] = strength * wall.normal[c];
        face.row[3 + c] =
            strength * (arm[a] * wall.normal[b] - arm[b] * wall.normal[a]);
      }
      if (fluid.sim2d)
        face.row[2] = face.row[3] = face.row[4] = Real{0};
      faces_.push_back(face);
    }
  }
  if (faces_.empty())
    return;
  const std::int64_t bodies = fluid.boundary_body_count;
  known_.assign(6 * bodies, Real{0});
  for (std::int64_t body = 0; body < bodies; ++body) {
    if (!isFree(body))
      continue;
    Real force[6] = {};
    for (std::int64_t t = 0; t < fluid.force_thread_stride; ++t) {
      const std::int64_t base = fluid.bodyForceBase(body, t);
      for (int c = 0; c < 3; ++c) {
        force[c] += fluid.body_force[base + c];
        force[3 + c] += fluid.body_torque[base + c];
      }
    }
    applyInverseMass(body, force, known_.data() + 6 * body);
    for (int c = 0; c < (fluid.sim2d ? 2 : 3); ++c)
      known_[6 * body + c] += gravity[c];
  }
}

void BodyCoupling::applyInverseMass(std::int64_t body, const Real *force,
                                    Real *out) const {
  const Real *inertia = fluid_.body_world_inertia_inverse + 9 * body;
  for (int c = 0; c < 3; ++c) {
    out[c] = fluid_.body_inv_mass[body] * force[c];
    out[3 + c] = inertia[3 * c] * force[3] + inertia[3 * c + 1] * force[4] +
                 inertia[3 * c + 2] * force[5];
  }
}

const std::vector<Real> &BodyCoupling::response(const Real *multiplier) {
  force_.assign(6 * fluid_.boundary_body_count, Real{0});
  response_.assign(force_.size(), Real{0});
  for (const Face &face : faces_) {
    const Real push = -face.weight * multiplier[face.particle];
    for (int k = 0; k < 6; ++k)
      force_[6 * face.body + k] += push * face.row[k];
  }
  for (std::int64_t body = 0; body < fluid_.boundary_body_count; ++body)
    if (fluid_.body_dynamic[body])
      applyInverseMass(body, force_.data() + 6 * body,
                       response_.data() + 6 * body);
  return response_;
}

void BodyCoupling::addRate(const std::vector<Real> &motion, Real factor,
                           bool plain, Real *out) const {
  for (const Face &face : faces_) {
    Real rate = Real{0};
    for (int k = 0; k < 6; ++k)
      rate += face.row[k] * motion[6 * face.body + k];
    out[face.particle] +=
        factor * (plain ? face.plain_ratio : Real{1}) * rate;
  }
}

void BodyCoupling::addDiagonal(Real *out) {
  for (const Face &face : faces_) {
    Real moved[6];
    applyInverseMass(face.body, face.row, moved);
    Real sum = Real{0};
    for (int k = 0; k < 6; ++k)
      sum += face.row[k] * moved[k];
    out[face.particle] += face.weight * sum;
  }
}

} // namespace hagelslag
