#include "hagelslag/solvers/dfsph/_face_areas.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Accepted error of the areas, relative to the plain SPH areas. Three times
// less lowers the numerical viscosity of a Taylor-Green vortex by a tenth.
constexpr double kTolerance = 3.0e-3;
constexpr int kWindow = 3;
constexpr std::int64_t kMaximumIterations = 500;

// In place inverse of a small symmetric positive definite matrix.
template <int N> void invert(Real (&a)[N][N]) {
  for (int k = 0; k < N; ++k) {
    const Real pivot = a[k][k] > Real{0} ? Real{1} / a[k][k] : Real{0};
    a[k][k] = Real{1};
    for (int c = 0; c < N; ++c)
      a[k][c] *= pivot;
    for (int r = 0; r < N; ++r) {
      if (r == k)
        continue;
      const Real factor = a[r][k];
      a[r][k] = Real{0};
      for (int c = 0; c < N; ++c)
        a[r][c] -= factor * a[k][c];
    }
  }
}

// The enclosed volume, the trace of the moment, is left free.
template <int D> inline void removeTrace(Real *z) {
  Real mean = Real{0};
  for (int c = 0; c < D; ++c)
    mean += z[(D + 1) * c + 1 + c];
  mean /= D;
  for (int c = 0; c < D; ++c)
    z[(D + 1) * c + 1 + c] -= mean;
}

} // namespace

// One particle's unknowns are, per component c of the area, the vector
// z_c = (l_c, M_c1 / s, ..) with s a length that makes them comparable. With
// q = (1, y / 2s), q' = (-1, y / 2s) and y = x_j - x_i the area of an edge is
//   A_ij,c = w_ij (q . z_i,c + q' . z_j,c),
// and the area of a wall face with p = (-1, distance n / s)
//   a_f = w_f sum_c n_c p . z_i,c.
template <int Dimension>
void FaceAreas::solve(const FluidModelView &fluid, const Real *edge_scale) {
  constexpr int D = Dimension, B = D + 1, U = D * B;
  const std::int64_t count = fluid.active_count;
  const std::int64_t *offsets = fluid.neighborhood.fluid_neighbor_offsets;
  const unsigned int *ids = fluid.neighborhood.fluid_neighbor_indices;
  const Real *x = fluid.positions;
  const Real length = Real{0.5} * fluid.support_radius;
  const Real half = Real{0.5} / length;

  const bool restart =
      restart_ ||
      multipliers_.size() != static_cast<std::size_t>(U * count);
  restart_ = false;
  multipliers_.resize(U * count);
  residual_.resize(U * count);
  preconditioned_.resize(U * count);
  direction_.resize(U * count);
  product_.resize(U * count);
  inverse_blocks_.resize(D * B * B * count);
  own_.resize(3 * count);
  edge_areas_.resize(3 * offsets[count]);
  wall_areas_.resize(fluid.wall_face_offsets[count]);

  const auto wallWeight = [&](std::int64_t i, const WallFace &face) {
    return fluid.volumes[i] * face.flux /
           std::max(face.distance, Real{0.05} * length);
  };
  const auto wallArea = [&](std::int64_t i, const WallFace &face,
                            const Real *z) {
    Real value = Real{0};
    for (int c = 0; c < D; ++c) {
      Real part = -z[B * c];
      for (int b = 0; b < D; ++b)
        part += face.distance / length * face.normal[b] * z[B * c + 1 + b];
      value += face.normal[c] * part;
    }
    return wallWeight(i, face) * value;
  };

  const auto apply = [&](const std::vector<Real> &in, std::vector<Real> &out) {
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid.neighborhood, count);
      for (std::int64_t i = range.begin; i < range.end; ++i) {
        const Real *zi = in.data() + U * i;
        const Real *z = in.data();
        Real sum[U] = {};
        const Real xi = x[3 * i], yi = x[3 * i + 1], zi3 = x[3 * i + 2];
        const Real volume = fluid.volumes[i];
#pragma omp simd reduction(+ : sum)
        for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
          const std::int64_t j = static_cast<std::int64_t>(ids[e]);
          const Real w = -volume * edge_scale[e];
          const Real y[3] = {half * (x[3 * j] - xi), half * (x[3 * j + 1] - yi),
                             half * (x[3 * j + 2] - zi3)};
          for (int c = 0; c < D; ++c) {
            Real area = zi[B * c] - z[U * j + B * c];
            for (int b = 0; b < D; ++b)
              area += y[b] * (zi[B * c + 1 + b] + z[U * j + B * c + 1 + b]);
            area *= w;
            sum[B * c] += area;
            for (int b = 0; b < D; ++b)
              sum[B * c + 1 + b] += y[b] * area;
          }
        }
        for (std::int64_t f = fluid.wall_face_offsets[i];
             f < fluid.wall_face_offsets[i + 1]; ++f) {
          const WallFace &face = fluid.wall_faces[f];
          const Real area = wallArea(i, face, zi);
          for (int c = 0; c < D; ++c) {
            sum[B * c] -= area * face.normal[c];
            for (int b = 0; b < D; ++b)
              sum[B * c + 1 + b] += area * face.normal[c] * face.normal[b] *
                                    face.distance / length;
          }
        }
        removeTrace<D>(sum);
        for (int k = 0; k < U; ++k)
          out[U * i + k] = sum[k];
      }
    }
  };
  const auto dot = [&](const std::vector<Real> &a, const std::vector<Real> &b) {
    double sum = 0.0;
#pragma omp parallel for simd schedule(static) reduction(+ : sum)
    for (std::int64_t k = 0; k < U * count; ++k)
      sum += static_cast<double>(a[k]) * b[k];
    return sum;
  };
  const auto precondition = [&] {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
      for (int c = 0; c < D; ++c) {
        const Real *block = inverse_blocks_.data() + B * B * (D * i + c);
        const Real *r = residual_.data() + U * i + B * c;
        for (int a = 0; a < B; ++a) {
          Real value = Real{0};
          for (int b = 0; b < B; ++b)
            value += block[B * a + b] * r[b];
          preconditioned_[U * i + B * c + a] = value;
        }
      }
      removeTrace<D>(preconditioned_.data() + U * i);
    }
  };

  // The diagonal blocks. The first solve starts from the plain SPH areas, l = 0
  // and M = 2, later ones from the previous step. Every update has zero trace,
  // so all of them have the same trace of M and with it the same solution.
  double target = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : target)
  for (std::int64_t i = 0; i < count; ++i) {
    Real pairs[B][B] = {};
    for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
      const std::int64_t j = static_cast<std::int64_t>(ids[e]);
      const Real w = -fluid.volumes[i] * edge_scale[e];
      Real q[B] = {Real{1}};
      for (int b = 0; b < D; ++b)
        q[1 + b] = half * (x[3 * j + b] - x[3 * i + b]);
      for (int a = 0; a < B; ++a)
        for (int b = 0; b < B; ++b)
          pairs[a][b] += w * q[a] * q[b];
    }
    for (int c = 0; c < D; ++c) {
      Real block[B][B];
      std::copy_n(&pairs[0][0], B * B, &block[0][0]);
      for (std::int64_t f = fluid.wall_face_offsets[i];
           f < fluid.wall_face_offsets[i + 1]; ++f) {
        const WallFace &face = fluid.wall_faces[f];
        Real p[B] = {Real{-1}};
        for (int b = 0; b < D; ++b)
          p[1 + b] = face.distance / length * face.normal[b];
        const Real w =
            wallWeight(i, face) * face.normal[c] * face.normal[c];
        for (int a = 0; a < B; ++a)
          for (int b = 0; b < B; ++b)
            block[a][b] += w * p[a] * p[b];
      }
      // Without enough neighbours a block is singular; a small multiple of the
      // diagonal keeps its inverse bounded.
      for (int a = 0; a < B; ++a)
        block[a][a] *= Real{1.001};
      invert(block);
      std::copy_n(&block[0][0], B * B,
                  inverse_blocks_.data() + B * B * (D * i + c));
      for (int b = 0; b < B && restart; ++b)
        multipliers_[U * i + B * c + b] =
            b == c + 1 ? Real{2} * length : Real{0};
    }
    target += 2.0 * D * fluid.volumes[i]; // of the plain SPH areas
  }

  apply(multipliers_, product_);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    for (int k = 0; k < U; ++k)
      residual_[U * i + k] = -product_[U * i + k];
    if (!fluid.active[i])
      std::fill_n(residual_.data() + U * i, U, Real{0});
  }
  precondition();
  direction_ = preconditioned_;
  double rho = dot(residual_, preconditioned_);
  // e.K e, with e the error of the multipliers, is the squared error of the
  // areas in the weighted norm that they minimise. Conjugate gradients reduce it
  // by alpha rho per iteration, so the last few reductions estimate what is
  // left (Hestenes & Stiefel). A small residual alone says little: smooth modes
  // of K are so soft that they hide a large error.
  double recent[kWindow];
  std::fill_n(recent, kWindow, std::numeric_limits<double>::max());
  iterations_ = 0;
  while (iterations_ < kMaximumIterations) {
    double left = 0.0;
    for (const double value : recent)
      left = std::max(left, value);
    if (left <= kTolerance * kTolerance * target)
      break;
    apply(direction_, product_);
    const double curvature = dot(direction_, product_);
    if (!(curvature > 0.0))
      break;
    const Real alpha = static_cast<Real>(rho / curvature);
    recent[iterations_ % kWindow] = rho * alpha;
#pragma omp parallel for simd schedule(static)
    for (std::int64_t k = 0; k < U * count; ++k) {
      multipliers_[k] += alpha * direction_[k];
      residual_[k] -= alpha * product_[k];
    }
    precondition();
    const double next = dot(residual_, preconditioned_);
    const Real beta = static_cast<Real>(next / rho);
#pragma omp parallel for simd schedule(static)
    for (std::int64_t k = 0; k < U * count; ++k)
      direction_[k] = preconditioned_[k] + beta * direction_[k];
    rho = next;
    ++iterations_;
  }

#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      const Real *zi = multipliers_.data() + U * i;
      Real total[3] = {};
      for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        const Real *zj = multipliers_.data() + U * j;
        const Real w = -fluid.volumes[i] * edge_scale[e];
        Real *area = edge_areas_.data() + 3 * e;
        area[2] = Real{0};
        for (int c = 0; c < D; ++c) {
          area[c] = zi[B * c] - zj[B * c];
          for (int b = 0; b < D; ++b)
            area[c] += half * (x[3 * j + b] - x[3 * i + b]) *
                       (zi[B * c + 1 + b] + zj[B * c + 1 + b]);
          area[c] *= w;
          total[c] -= Real{0.5} * area[c];
        }
      }
      for (std::int64_t f = fluid.wall_face_offsets[i];
           f < fluid.wall_face_offsets[i + 1]; ++f) {
        wall_areas_[f] = wallArea(i, fluid.wall_faces[f], zi);
        for (int c = 0; c < D; ++c)
          total[c] += wall_areas_[f] * fluid.wall_faces[f].normal[c];
      }
      std::copy_n(total, 3, own_.data() + 3 * i);
    }
  }
}

void FaceAreas::update(const FluidModelView &fluid, const Real *edge_scale) {
  if (fluid.sim2d)
    solve<2>(fluid, edge_scale);
  else
    solve<3>(fluid, edge_scale);
}

} // namespace hagelslag
