#include "hagelslag/solvers/dfsph/_corrected_projection.h"

#include <algorithm>
#include <cmath>

#include <omp.h>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_edge_iteration.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Mirroring doubles the wall term: v_b - v_i = 2 (v_wall - v_i) . n n.
constexpr Real kMirror = Real{2};

// Upper bound on 1/L. In the interior the moment matrix is close to 1 and a
// flat free surface halves it in one direction. A particle with neighbours on
// a line or none at all has no divergence in the missing directions, so those
// eigenvalues are not inverted but bounded.
constexpr Real kSmallestMoment = Real{0.3};

inline void invertMoment(const Real *m, Real *inverse) {
  const Real reach = std::min(
      {m[0] - std::fabs(m[3]) - std::fabs(m[4]),
       m[1] - std::fabs(m[3]) - std::fabs(m[5]),
       m[2] - std::fabs(m[4]) - std::fabs(m[5])});
  if (reach > kSmallestMoment) { // Gershgorin: every eigenvalue is above it
    const Real cxx = m[1] * m[2] - m[5] * m[5];
    const Real cxy = m[4] * m[5] - m[3] * m[2];
    const Real cxz = m[3] * m[5] - m[1] * m[4];
    const Real scale = Real{1} / (m[0] * cxx + m[3] * cxy + m[4] * cxz);
    inverse[0] = cxx * scale;
    inverse[1] = (m[0] * m[2] - m[4] * m[4]) * scale;
    inverse[2] = (m[0] * m[1] - m[3] * m[3]) * scale;
    inverse[3] = cxy * scale;
    inverse[4] = cxz * scale;
    inverse[5] = (m[3] * m[4] - m[0] * m[5]) * scale;
    return;
  }
  // Cyclic Jacobi.
  Real a[3][3] = {{m[0], m[3], m[4]}, {m[3], m[1], m[5]}, {m[4], m[5], m[2]}};
  Real v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 8; ++sweep) {
    if (std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[1][2]) <
        Real{1.0e-7})
      break;
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        if (a[p][q] == Real{0})
          continue;
        const Real theta = (a[q][q] - a[p][p]) / (Real{2} * a[p][q]);
        const Real t = (theta >= Real{0} ? Real{1} : Real{-1}) /
                       (std::fabs(theta) + std::sqrt(theta * theta + Real{1}));
        const Real c = Real{1} / std::sqrt(t * t + Real{1});
        const Real s = t * c;
        for (int k = 0; k < 3; ++k) {
          const Real akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const Real apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
          const Real vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  std::fill_n(inverse, 6, Real{0});
  for (int k = 0; k < 3; ++k) {
    const Real value = Real{1} / std::max(a[k][k], kSmallestMoment);
    inverse[0] += value * v[0][k] * v[0][k];
    inverse[1] += value * v[1][k] * v[1][k];
    inverse[2] += value * v[2][k] * v[2][k];
    inverse[3] += value * v[0][k] * v[1][k];
    inverse[4] += value * v[0][k] * v[2][k];
    inverse[5] += value * v[1][k] * v[2][k];
  }
}

// Pushes a dynamic body with -mass * acceleration * n, acting on the wall.
inline void reactOnBody(const FluidModelView &fluid, std::int64_t i,
                        const WallFace &face, Real acceleration) {
  if (fluid.body_force == nullptr || fluid.body_torque == nullptr ||
      fluid.body_dynamic == nullptr || !fluid.body_dynamic[face.body])
    return;
  const Real push = acceleration * fluid.density0 * fluid.volumes[i];
  const Real *center = fluid.body_position + 3 * face.body;
  Real force[3], arm[3];
  for (int c = 0; c < 3; ++c) {
    force[c] = -push * face.normal[c];
    arm[c] = fluid.positions[3 * i + c] - face.distance * face.normal[c] -
             center[c];
  }
  const std::int64_t base = fluid.bodyForceBase(face.body, omp_get_thread_num());
  for (int c = 0; c < 3; ++c)
    fluid.body_force[base + c] += force[c];
  fluid.body_torque[base] += arm[1] * force[2] - arm[2] * force[1];
  fluid.body_torque[base + 1] += arm[2] * force[0] - arm[0] * force[2];
  fluid.body_torque[base + 2] += arm[0] * force[1] - arm[1] * force[0];
}

inline Real normalCorrection(const Real *correction, const Real *n) {
  Real ln[3];
  multiplySymmetric(correction, n, ln);
  return n[0] * ln[0] + n[1] * ln[1] + n[2] * ln[2];
}

} // namespace

Real CorrectedProjection::wallStrength(const FluidModelView &fluid,
                                       std::int64_t i,
                                       std::int64_t f) const {
  if (enclosed_)
    return areas_.walls()[f] / fluid.volumes[i];
  const WallFace &face = fluid.wall_faces[f];
  return kMirror * face.flux *
         normalCorrection(correction_.data() + 6 * i, face.normal);
}

Real CorrectedProjection::plainWallStrength(const FluidModelView &fluid,
                                            std::int64_t f) {
  return kMirror * fluid.wall_faces[f].flux;
}

void CorrectedProjection::update(const FluidModelView &fluid, bool enclosed) {
  enclosed_ = enclosed;
  const std::int64_t count = fluid.active_count;
  correction_.resize(6 * count);
  gradient_sum_.resize(3 * count);
  stress_.resize(6 * count);
  corrected_wall_.resize(3 * count);
  plain_wall_.resize(3 * count);
  corrected_wall_motion_.resize(count);
  plain_wall_motion_.resize(count);
  corrected_diagonal_.resize(count);
  plain_diagonal_.resize(count);
  // The sweeps read one scalar per edge. The search caches it, except when the
  // optional RKPM correction asks for full gradient vectors instead.
  edge_scale_ = fluid.neighborhood.fluid_volume_gradient_scale;
  if (edge_scale_ == nullptr) {
    edge_scale_storage_.resize(
        fluid.neighborhood.fluid_neighbor_offsets[count]);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
      std::int64_t edge = fluid.neighborhood.fluid_neighbor_offsets[i];
      forEachFluidEdge(fluid, i, [&](std::int64_t, Real scale, const Real *) {
        edge_scale_storage_[edge++] = scale;
      });
    }
    edge_scale_ = edge_scale_storage_.data();
  }
  if (enclosed)
    areas_.update(fluid, edge_scale_);

#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      Real moment[6] = {};
      Real square[6] = {}; // sum_j V_j^2 grad W_ij (x) grad W_ij
      Real *gradient_sum = gradient_sum_.data() + 3 * i;
      std::fill_n(gradient_sum, 3, Real{0});
      forEachFluidEdge(fluid, i, [&](std::int64_t, Real scale, const Real *dx) {
        for (int c = 0; c < 3; ++c)
          gradient_sum[c] += scale * dx[c];
        const Real product[6] = {dx[0] * dx[0], dx[1] * dx[1], dx[2] * dx[2],
                                 dx[0] * dx[1], dx[0] * dx[2], dx[1] * dx[2]};
        for (int k = 0; k < 6; ++k) {
          moment[k] -= scale * product[k];
          square[k] += scale * scale * product[k];
        }
      });
      const std::int64_t begin = fluid.wall_face_offsets[i], end = fluid.wall_face_offsets[i + 1];
      for (std::int64_t f = begin; f < end; ++f) {
        const WallFace &face = fluid.wall_faces[f];
        const Real size = kMirror * face.flux * face.distance;
        const Real *n = face.normal;
        moment[0] += size * n[0] * n[0];
        moment[1] += size * n[1] * n[1];
        moment[2] += size * n[2] * n[2];
        moment[3] += size * n[0] * n[1];
        moment[4] += size * n[0] * n[2];
        moment[5] += size * n[1] * n[2];
      }
      if (fluid.sim2d) {
        moment[2] = Real{1};
        moment[4] = moment[5] = Real{0};
      }
      Real *correction = correction_.data() + 6 * i;
      invertMoment(moment, correction);

      Real *corrected = corrected_wall_.data() + 3 * i;
      Real *plain = plain_wall_.data() + 3 * i;
      std::fill_n(corrected, 3, Real{0});
      std::fill_n(plain, 3, Real{0});
      corrected_wall_motion_[i] = plain_wall_motion_[i] = Real{0};
      for (std::int64_t f = begin; f < end; ++f) {
        const WallFace &face = fluid.wall_faces[f];
        const Real *n = face.normal;
        const Real strength = wallStrength(fluid, i, f);
        const Real speed = face.velocity[0] * n[0] + face.velocity[1] * n[1] +
                           face.velocity[2] * n[2];
        const Real flux = kMirror * face.flux;
        for (int c = 0; c < 3; ++c) {
          plain[c] += flux * n[c];
          corrected[c] += strength * n[c];
        }
        plain_wall_motion_[i] += flux * speed;
        corrected_wall_motion_[i] += strength * speed;
      }

      // |D^T e_i|^2: own response and that of the neighbours,
      // sum_j |L_i V_j grad W_ij|^2 = L_i^2 : square.
      const Real *l = correction;
      const Real squared[6] = {
          l[0] * l[0] + l[3] * l[3] + l[4] * l[4],
          l[3] * l[3] + l[1] * l[1] + l[5] * l[5],
          l[4] * l[4] + l[5] * l[5] + l[2] * l[2],
          l[0] * l[3] + l[3] * l[1] + l[4] * l[5],
          l[0] * l[4] + l[3] * l[5] + l[4] * l[2],
          l[3] * l[4] + l[1] * l[5] + l[5] * l[2]};
      Real &plain_diagonal = plain_diagonal_[i];
      Real &corrected_diagonal = corrected_diagonal_[i];
      plain_diagonal = square[0] + square[1] + square[2];
      corrected_diagonal = Real{0};
      for (int k = 0; k < 6; ++k)
        corrected_diagonal += (k < 3 ? Real{1} : Real{2}) * squared[k] * square[k];
      Real own[3];
      multiplySymmetric(l, gradient_sum, own);
      for (int c = 0; c < 3; ++c) {
        own[c] = corrected[c] - own[c];
        corrected_diagonal += own[c] * own[c];
        const Real plain_own = plain[c] - gradient_sum[c];
        plain_diagonal += plain_own * plain_own;
      }
    }
  }
}

void CorrectedProjection::Operator::prepare(const Real *multiplier,
                                            std::int64_t i,
                                            Real *stress) const {
  if (correction == nullptr) // plain pair or face areas
    return;
  for (int c = 0; c < 6; ++c)
    stress[6 * i + c] = multiplier[i] * correction[6 * i + c];
}

// The two sweeps below are the whole cost of the solver. Terms of particle i
// itself are taken out of the sums (gradient_sum = sum_j V_j grad W_ij), which
// leaves plain reductions over the neighbours that vectorise.

void CorrectedProjection::Operator::acceleration(const Real *multiplier,
                                                 const Real *stress,
                                                 std::int64_t i,
                                                 Real *out) const {
  Real ax = Real{0}, ay = Real{0}, az = Real{0};
  if (edge_area != nullptr && fluid->active[i]) {
    const std::int64_t begin = fluid->neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid->neighborhood.fluid_neighbor_offsets[i + 1];
    const unsigned int *ids = fluid->neighborhood.fluid_neighbor_indices;
#pragma omp simd reduction(+ : ax, ay, az)
    for (std::int64_t e = begin; e < end; ++e) {
      const Real other = multiplier[ids[e]];
      ax -= other * edge_area[3 * e];
      ay -= other * edge_area[3 * e + 1];
      az -= other * edge_area[3 * e + 2];
    }
    const Real scale = Real{1} / fluid->volumes[i];
    const Real *own = own_area + 3 * i;
    ax = scale * (Real{0.5} * ax + multiplier[i] * own[0]);
    ay = scale * (Real{0.5} * ay + multiplier[i] * own[1]);
    az = scale * (Real{0.5} * az + multiplier[i] * own[2]);
  } else if (fluid->active[i]) {
    const std::int64_t begin = fluid->neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t end = fluid->neighborhood.fluid_neighbor_offsets[i + 1];
    const unsigned int *ids = fluid->neighborhood.fluid_neighbor_indices;
    const Real *scale = edge_scale;
    const Real *x = fluid->positions;
    const Real xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
    const Real *g = gradient_sum + 3 * i;
    if (correction == nullptr) {
#pragma omp simd reduction(+ : ax, ay, az)
      for (std::int64_t e = begin; e < end; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real f = scale[e] * multiplier[j];
        ax -= f * (xi - x[3 * j]);
        ay -= f * (yi - x[3 * j + 1]);
        az -= f * (zi - x[3 * j + 2]);
      }
      ax += multiplier[i] * (wall[3 * i] - g[0]);
      ay += multiplier[i] * (wall[3 * i + 1] - g[1]);
      az += multiplier[i] * (wall[3 * i + 2] - g[2]);
    } else if (fluid->sim2d) {
#pragma omp simd reduction(+ : ax, ay)
      for (std::int64_t e = begin; e < end; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real gx = scale[e] * (xi - x[3 * j]);
        const Real gy = scale[e] * (yi - x[3 * j + 1]);
        const Real *t = stress + 6 * j;
        ax -= t[0] * gx + t[3] * gy;
        ay -= t[3] * gx + t[1] * gy;
      }
      const Real *t = stress + 6 * i;
      ax += multiplier[i] * wall[3 * i] - t[0] * g[0] - t[3] * g[1];
      ay += multiplier[i] * wall[3 * i + 1] - t[3] * g[0] - t[1] * g[1];
    } else {
#pragma omp simd reduction(+ : ax, ay, az)
      for (std::int64_t e = begin; e < end; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real gx = scale[e] * (xi - x[3 * j]);
        const Real gy = scale[e] * (yi - x[3 * j + 1]);
        const Real gz = scale[e] * (zi - x[3 * j + 2]);
        const Real *t = stress + 6 * j;
        ax -= t[0] * gx + t[3] * gy + t[4] * gz;
        ay -= t[3] * gx + t[1] * gy + t[5] * gz;
        az -= t[4] * gx + t[5] * gy + t[2] * gz;
      }
      Real own[3];
      multiplySymmetric(stress + 6 * i, g, own);
      ax += multiplier[i] * wall[3 * i] - own[0];
      ay += multiplier[i] * wall[3 * i + 1] - own[1];
      az += multiplier[i] * wall[3 * i + 2] - own[2];
    }
  }
  out[3 * i] = ax;
  out[3 * i + 1] = ay;
  out[3 * i + 2] = fluid->sim2d ? Real{0} : az;
}

Real CorrectedProjection::Operator::divergence(const Real *velocities,
                                               std::int64_t i,
                                               bool linear) const {
  if (!fluid->active[i])
    return Real{0};
  const std::int64_t begin = fluid->neighborhood.fluid_neighbor_offsets[i];
  const std::int64_t end = fluid->neighborhood.fluid_neighbor_offsets[i + 1];
  const unsigned int *ids = fluid->neighborhood.fluid_neighbor_indices;
  const Real *v = velocities;
  if (edge_area != nullptr) {
    Real flow = Real{0};
#pragma omp simd reduction(+ : flow)
    for (std::int64_t e = begin; e < end; ++e) {
      const std::int64_t j = static_cast<std::int64_t>(ids[e]);
      flow += edge_area[3 * e] * v[3 * j] + edge_area[3 * e + 1] * v[3 * j + 1] +
              edge_area[3 * e + 2] * v[3 * j + 2];
    }
    flow *= Real{0.5};
    for (int c = 0; c < 3; ++c)
      flow += own_area[3 * i + c] * v[3 * i + c];
    return flow / fluid->volumes[i] -
           (linear ? Real{0} : wall_motion[i]);
  }
  const Real *scale = edge_scale;
  const Real *x = fluid->positions;
  const Real xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2];
  const Real vx = v[3 * i], vy = v[3 * i + 1], vz = v[3 * i + 2];
  const Real *g = gradient_sum + 3 * i;
  Real value = Real{0};
  if (correction == nullptr) {
#pragma omp simd reduction(+ : value)
    for (std::int64_t e = begin; e < end; ++e) {
      const std::int64_t j = static_cast<std::int64_t>(ids[e]);
      value += scale[e] * (v[3 * j] * (xi - x[3 * j]) +
                           v[3 * j + 1] * (yi - x[3 * j + 1]) +
                           v[3 * j + 2] * (zi - x[3 * j + 2]));
    }
    value -= vx * g[0] + vy * g[1] + vz * g[2];
  } else {
    // L_i is constant over the row: contract the velocity gradient with it.
    const Real *l = correction + 6 * i;
    Real own[3];
    multiplySymmetric(l, g, own);
    if (fluid->sim2d) {
      Real xx = Real{0}, yy = Real{0}, xy = Real{0};
#pragma omp simd reduction(+ : xx, yy, xy)
      for (std::int64_t e = begin; e < end; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real gx = scale[e] * (xi - x[3 * j]);
        const Real gy = scale[e] * (yi - x[3 * j + 1]);
        xx += v[3 * j] * gx;
        yy += v[3 * j + 1] * gy;
        xy += v[3 * j] * gy + v[3 * j + 1] * gx;
      }
      value = l[0] * xx + l[1] * yy + l[3] * xy - vx * own[0] - vy * own[1];
    } else {
      Real xx = Real{0}, yy = Real{0}, zz = Real{0};
      Real xy = Real{0}, xz = Real{0}, yz = Real{0};
#pragma omp simd reduction(+ : xx, yy, zz, xy, xz, yz)
      for (std::int64_t e = begin; e < end; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real gx = scale[e] * (xi - x[3 * j]);
        const Real gy = scale[e] * (yi - x[3 * j + 1]);
        const Real gz = scale[e] * (zi - x[3 * j + 2]);
        const Real u = v[3 * j], w = v[3 * j + 1], q = v[3 * j + 2];
        xx += u * gx;
        yy += w * gy;
        zz += q * gz;
        xy += u * gy + w * gx;
        xz += u * gz + q * gx;
        yz += w * gz + q * gy;
      }
      value = l[0] * xx + l[1] * yy + l[2] * zz + l[3] * xy + l[4] * xz +
              l[5] * yz - vx * own[0] - vy * own[1] - vz * own[2];
    }
  }
  value += wall[3 * i] * vx + wall[3 * i + 1] * vy + wall[3 * i + 2] * vz;
  if (!linear)
    value -= wall_motion[i];
  return value;
}

Real CorrectedProjection::Operator::diagonal(std::int64_t i) const {
  if (!fluid->active[i])
    return Real{0};
  if (edge_area != nullptr) {
    const unsigned int *ids = fluid->neighborhood.fluid_neighbor_indices;
    Real sum = Real{0};
    for (int c = 0; c < 3; ++c)
      sum += own_area[3 * i + c] * own_area[3 * i + c] / fluid->volumes[i];
    for (std::int64_t e = fluid->neighborhood.fluid_neighbor_offsets[i];
         e < fluid->neighborhood.fluid_neighbor_offsets[i + 1]; ++e)
      for (int c = 0; c < 3; ++c)
        sum += Real{0.25} * edge_area[3 * e + c] * edge_area[3 * e + c] /
               fluid->volumes[ids[e]];
    return sum / fluid->volumes[i];
  }
  return stored_diagonal[i];
}

void CorrectedProjection::addWallHydrostaticPressure(
    const FluidModelView &fluid, const Real *gravity,
    Real *accelerations) const {
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < fluid.active_count; ++i) {
    for (std::int64_t f = fluid.wall_face_offsets[i];
         f < fluid.wall_face_offsets[i + 1]; ++f) {
      const WallFace &face = fluid.wall_faces[f];
      const Real *n = face.normal;
      const Real along =
          gravity[0] * n[0] + gravity[1] * n[1] + gravity[2] * n[2];
      const Real push = -along * face.distance * wallStrength(fluid, i, f);
      for (int c = 0; c < 3 && accelerations != nullptr; ++c)
        accelerations[3 * i + c] += push * n[c];
      reactOnBody(fluid, i, face, push);
    }
  }
}

void CorrectedProjection::velocityChange(const FluidModelView &fluid,
                                         const Real *velocities,
                                         std::int64_t i,
                                         const Real *displacement,
                                         Real *out) const {
  out[0] = out[1] = out[2] = Real{0};
  if (!fluid.active[i])
    return;
  Real direction[3];
  multiplySymmetric(correction_.data() + 6 * i, displacement, direction);
  const Real *v = velocities + 3 * i;
  forEachFluidEdge(fluid, i, [&](std::int64_t j, Real scale, const Real *dx) {
    const Real weight = scale * (dx[0] * direction[0] + dx[1] * direction[1] +
                                 dx[2] * direction[2]);
    for (int c = 0; c < 3; ++c)
      out[c] += weight * (velocities[3 * j + c] - v[c]);
  });
  for (std::int64_t f = fluid.wall_face_offsets[i];
       f < fluid.wall_face_offsets[i + 1]; ++f) {
    const WallFace &face = fluid.wall_faces[f];
    const Real *n = face.normal;
    const Real approach = (face.velocity[0] - v[0]) * n[0] +
                          (face.velocity[1] - v[1]) * n[1] +
                          (face.velocity[2] - v[2]) * n[2];
    const Real weight = -kMirror * face.flux * approach *
                        (n[0] * direction[0] + n[1] * direction[1] +
                         n[2] * direction[2]);
    for (int c = 0; c < 3; ++c)
      out[c] += weight * n[c];
  }
}

void CorrectedProjection::addBodyReaction(const FluidModelView &fluid,
                                          const Real *multiplier) const {
  if (fluid.body_force == nullptr)
    return;
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < fluid.active_count; ++i) {
    for (std::int64_t f = fluid.wall_face_offsets[i];
         f < fluid.wall_face_offsets[i + 1]; ++f) {
      const WallFace &face = fluid.wall_faces[f];
      reactOnBody(fluid, i, face,
                  multiplier[i] * wallStrength(fluid, i, f));
    }
  }
}

} // namespace hagelslag
