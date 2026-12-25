#include "hagelslag/forces/viscosity/_viscosity_weiler2018_corrected.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/boundaries/_wall_face.h"
#include "hagelslag/solvers/sph/_edge_iteration.h"
#include "hagelslag/solvers/sph/_linear_gradient.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

constexpr Real kRoot2 = Real{1.4142135623730950488};

// Symmetric tensors as vectors with the same inner product:
// (xx, yy, sqrt2 xy) and (xx, yy, zz, sqrt2 yz, sqrt2 xz, sqrt2 xy).
template <int D> constexpr int kSize = D == 2 ? 3 : 6;
template <int D> constexpr int kPacked = kSize<D> * (kSize<D> + 1) / 2;

// (a b + b a) / 2
template <int D>
inline void product(const Real *a, const Real *b, Real *out) {
  constexpr Real half = Real{0.5} * kRoot2;
  if constexpr (D == 2) {
    out[0] = a[0] * b[0];
    out[1] = a[1] * b[1];
    out[2] = half * (a[0] * b[1] + a[1] * b[0]);
  } else {
    out[0] = a[0] * b[0];
    out[1] = a[1] * b[1];
    out[2] = a[2] * b[2];
    out[3] = half * (a[1] * b[2] + a[2] * b[1]);
    out[4] = half * (a[0] * b[2] + a[2] * b[0]);
    out[5] = half * (a[0] * b[1] + a[1] * b[0]);
  }
}

// Tensor indices of the entries above.
template <int D>
constexpr std::array<int, 6> kRow = D == 2 ? std::array<int, 6>{0, 1, 0}
                                           : std::array<int, 6>{0, 1, 2, 1, 0, 0};
template <int D>
constexpr std::array<int, 6> kColumn =
    D == 2 ? std::array<int, 6>{0, 1, 1} : std::array<int, 6>{0, 1, 2, 2, 2, 1};

template <int N> inline Real inner(const Real *a, const Real *b) {
  Real sum = Real{0};
  for (int k = 0; k < N; ++k)
    sum += a[k] * b[k];
  return sum;
}

// Integrals over the half space beyond a flat wall at the distance q h, divided
// by h times the flux, the same integral of w y. With n the direction to the
// wall and t along it:
//   nnnn = w y^2 (r.n)^2,  nntt = w y^2 (r.t)^2,  tttt = w x^2 (r.t)^4.
struct WallMoments {
  Real nnnn, nntt, tttt;
};

template <int D> class WallMomentTable {
public:
  WallMomentTable() {
    for (int k = 0; k <= kCells; ++k)
      values_[k] = integrate(static_cast<double>(k) / kCells);
  }
  WallMoments operator()(Real q) const {
    const Real place = std::clamp(q, Real{0}, Real{1}) * kCells;
    const int cell = std::min(static_cast<int>(place), kCells - 1);
    const Real t = place - cell;
    const WallMoments &a = values_[cell], &b = values_[cell + 1];
    return {a.nnnn + t * (b.nnnn - a.nnnn), a.nntt + t * (b.nntt - a.nntt),
            a.tttt + t * (b.tttt - a.tttt)};
  }

private:
  static constexpr int kCells = 256;

  static WallMoments integrate(double q) {
    if (q >= 1.0) // Only the point straight ahead is left.
      return {Real{1}, Real{0}, Real{0}};
    double flux = 0.0, nnnn = 0.0, nntt = 0.0, tttt = 0.0;
    const auto add = [&](double low, double high) {
      constexpr int kPoints = 200;
      // r = low + (high - low) s^2 removes the root at the wall. Midpoints.
      for (int k = 0; k < kPoints; ++k) {
        const double s = (k + 0.5) / kPoints;
        const double r = low + (high - low) * s * s;
        const double slope = r <= 0.5 ? 6.0 * (2.0 * r - 3.0 * r * r)
                                      : 6.0 * (1.0 - r) * (1.0 - r); // -W'
        const double c = std::min(q / r, 1.0);
        double weight = slope * 2.0 * s * (high - low) / kPoints;
        if constexpr (D == 2) {
          weight *= r;
          const double a = std::acos(c);
          flux += weight * 2.0 * std::sin(a);
          nnnn += weight * r * (0.75 * a + 0.5 * std::sin(2 * a) +
                                std::sin(4 * a) / 16.0);
          nntt += weight * r * (0.25 * a - std::sin(4 * a) / 16.0);
          tttt += weight * r * (0.75 * a - 0.5 * std::sin(2 * a) +
                                std::sin(4 * a) / 16.0);
        } else {
          weight *= r * r;
          const double one = 1.0 - c, three = (1.0 - c * c * c) / 3.0;
          const double five = (1.0 - c * c * c * c * c) / 5.0;
          flux += weight * (1.0 - c * c); // over pi, like the others
          nnnn += weight * r * 2.0 * five;
          nntt += weight * r * (three - five);
          tttt += weight * r * 0.75 * (one - 2.0 * three + five);
        }
      }
    };
    if (q < 0.5) {
      add(q, 0.5);
      add(0.5, 1.0);
    } else {
      add(q, 1.0);
    }
    return {static_cast<Real>(nnnn / flux), static_cast<Real>(nntt / flux),
            static_cast<Real>(tttt / flux)};
  }

  std::array<WallMoments, kCells + 1> values_;
};

// What a wall adds to the sums of one element.
template <int D> struct Wall {
  static constexpr int N = kSize<D>;
  Real normal[3], tangent[2][3];
  Real nn[N], tt[2][N], nt[2][N]; // n n, t t and sqrt2 (n t + t n) / 2
  Real distance;
  WallMoments moment;

  Wall(const FluidModelView &fluid, const WallFace &face, Real slip,
       Real smallest_distance) {
    static const WallMomentTable<D> table;
    distance = std::max(face.distance, smallest_distance);
    moment = table(distance / fluid.support_radius);
    const Real scale = slip * face.flux * fluid.support_radius;
    moment.nnnn *= scale;
    moment.nntt *= scale;
    moment.tttt *= scale;
    std::copy_n(face.normal, 3, normal);
    if constexpr (D == 2) {
      tangent[0][0] = -normal[1];
      tangent[0][1] = normal[0];
      tangent[0][2] = Real{0};
    } else {
      const int least =
          std::fabs(normal[0]) < std::fabs(normal[1])
              ? (std::fabs(normal[0]) < std::fabs(normal[2]) ? 0 : 2)
              : (std::fabs(normal[1]) < std::fabs(normal[2]) ? 1 : 2);
      Real axis[3] = {};
      axis[least] = Real{1};
      cross(normal, axis, tangent[0]);
      const Real inverse = Real{1} / std::sqrt(inner<3>(tangent[0], tangent[0]));
      for (Real &c : tangent[0])
        c *= inverse;
      cross(normal, tangent[0], tangent[1]);
    }
    product<D>(normal, normal, nn);
    for (int t = 0; t < D - 1; ++t) {
      product<D>(tangent[t], tangent[t], tt[t]);
      product<D>(normal, tangent[t], nt[t]);
      for (Real &c : nt[t])
        c *= kRoot2;
    }
  }

  // Adds its fourth moment.
  void addMoment(Real (*c)[N]) const {
    const auto add = [&](Real value, const Real *a, const Real *b) {
      for (int p = 0; p < N; ++p)
        for (int q = 0; q < N; ++q)
          c[p][q] += value * a[p] * b[q];
    };
    add(moment.nnnn, nn, nn);
    for (int t = 0; t < D - 1; ++t) {
      add(moment.nntt, nn, tt[t]);
      add(moment.nntt, tt[t], nn);
      add(Real{2} * moment.nntt, nt[t], nt[t]);
      add(moment.tttt, tt[t], tt[t]);
    }
    if constexpr (D == 3) {
      add(moment.tttt / Real{3}, tt[0], tt[1]);
      add(moment.tttt / Real{3}, tt[1], tt[0]);
      Real tu[N];
      product<D>(tangent[0], tangent[1], tu);
      add(Real{4} * moment.tttt / Real{3}, tu, tu);
    }
  }

  // sum_j V_j w x b r r, the share of the velocity e of the element relative to the wall
  void addRate(const Real *e, Real *rate) const {
    const Real en = inner<3>(e, normal) / distance;
    for (int p = 0; p < N; ++p)
      rate[p] += en * moment.nnnn * nn[p];
    for (int t = 0; t < D - 1; ++t) {
      const Real et = kRoot2 * inner<3>(e, tangent[t]) / distance;
      for (int p = 0; p < N; ++p)
        rate[p] += moment.nntt * (en * tt[t][p] + et * nt[t][p]);
    }
  }

  // The derivative of (d + 2) / 2 sum_j V_j w b^2 + strain . rate.
  void addForce(const Real *e, const Real *strain, Real *out) const {
    const Real pair = Real{D + 2} / (distance * distance);
    Real along = pair * inner<3>(e, normal) * moment.nnnn +
                 moment.nnnn * inner<N>(strain, nn) / distance;
    for (int t = 0; t < D - 1; ++t) {
      along += moment.nntt * inner<N>(strain, tt[t]) / distance;
      const Real across =
          moment.nntt * (pair * inner<3>(e, tangent[t]) +
                         kRoot2 * inner<N>(strain, nt[t]) / distance);
      for (int c = 0; c < 3; ++c)
        out[c] += across * tangent[t][c];
    }
    for (int c = 0; c < 3; ++c)
      out[c] += along * normal[c];
  }

  static void cross(const Real *a, const Real *b, Real *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
  }
};

template <int N>
inline void multiplyPacked(const Real *packed, const Real *x, Real *out) {
  std::fill_n(out, N, Real{0});
  for (int p = 0; p < N; ++p) {
    for (int q = 0; q < p; ++q, ++packed) {
      out[p] += *packed * x[q];
      out[q] += *packed * x[p];
    }
    out[p] += *packed++ * x[p];
  }
}

double dot(const std::vector<Real> &a, const std::vector<Real> &b,
           const FluidModelView &fluid) {
  double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
  for (std::int64_t i = 0; i < fluid.active_count; ++i)
    sum += static_cast<double>(fluid.volumes[i]) *
           (static_cast<double>(a[3 * i]) * b[3 * i] +
            static_cast<double>(a[3 * i + 1]) * b[3 * i + 1] +
            static_cast<double>(a[3 * i + 2]) * b[3 * i + 2]);
  return sum;
}

// Velocity of an element relative to the wall, taken as part of a rigid body
// that reaches to the element. Then b = 0 if both turn together.
inline void relativeToWall(const FluidModelView &fluid, const WallFace &face,
                           const Real *velocity, Real *out) {
  for (int c = 0; c < 3; ++c)
    out[c] = velocity[c] - face.velocity[c];
  if (fluid.body_angular_velocity == nullptr)
    return;
  const Real *w = fluid.body_angular_velocity + 3 * face.body;
  const Real *n = face.normal;
  out[0] -= face.distance * (w[1] * n[2] - w[2] * n[1]);
  out[1] -= face.distance * (w[2] * n[0] - w[0] * n[2]);
  out[2] -= face.distance * (w[0] * n[1] - w[1] * n[0]);
}

} // namespace

template <int Dimension, bool Enclosed>
std::int64_t CorrectedWeiler::solve(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real dt, Real *accelerations,
                                    Real *velocity_change) {
  constexpr int D = Dimension, N = kSize<D>, P = kPacked<D>;
  constexpr Real kPair = Real{D + 2};
  const std::int64_t count = fluid.active_count;
  const Real strength = dt * parameters.viscosity;
  const Real slip = std::clamp(
      parameters.boundary_viscosity / parameters.viscosity, Real{0}, Real{1});
  const Real smallest_distance = Real{0.01} * parameters.particle_diameter;
  for (std::vector<Real> *field :
       {&predicted_, &residual_, &preconditioned_, &direction_, &product_})
    field->resize(3 * count);
  inverse_volume_.resize(count);
  moment_.resize(P * count);
  strain_.resize(N * count);
  stress_.resize(D * D * count);
  diagonal_.resize(6 * count);

  const LinearGradient &gradient = *fluid.linear_gradient;
  const auto wallArea = [&](std::int64_t i, std::int64_t f) {
    return gradient.wall_area != nullptr
               ? gradient.wall_area[f]
               : Real{2} * fluid.volumes[i] * fluid.wall_faces[f].flux;
  };
  // fn(face, area) for the gradient.
  const auto forEachFace = [&](std::int64_t i, const auto &operation) {
    for (std::int64_t f = fluid.wall_face_offsets[i];
         f < fluid.wall_face_offsets[i + 1]; ++f)
      operation(fluid.wall_faces[f], wallArea(i, f));
  };
  // The half space of fluid behind a wall, for the pair force.
  const auto forEachWall = [&](std::int64_t i, const auto &operation) {
    if (!(slip > Real{0}))
      return;
    for (std::int64_t f = fluid.wall_face_offsets[i];
         f < fluid.wall_face_offsets[i + 1]; ++f)
      if (fluid.wall_faces[f].flux > Real{0})
        operation(fluid.wall_faces[f],
                  Wall<D>(fluid, fluid.wall_faces[f], slip, smallest_distance));
  };
  // With y = x_i - x_j the sums over neighbours only need q = V_j w / y^2:
  //   V_j w b r = q (y . v) y,  V_j w x b r r = q (y . v) y y,
  //   V_j w x^2 r r r r = q y y y y,  and g_ij = -V_i V_j w y without areas.
  const std::int64_t *offsets = fluid.neighborhood.fluid_neighbor_offsets;
  const unsigned int *ids = fluid.neighborhood.fluid_neighbor_indices;
  const Real *x = fluid.positions, *areas = gradient.edge_area;
  pair_.resize(offsets[count]);
  // Velocity relative to a wall as the gradient sees it.
  const auto slipping = [&](const Real *n, Real *e) {
    const Real normal = inner<3>(e, n);
    for (int c = 0; c < 3; ++c)
      e[c] = slip * e[c] + (Real{1} - slip) * normal * n[c];
  };
  // a L
  const auto correct = [&](std::int64_t i, const Real *a, Real *out) {
    if (gradient.correction == nullptr) {
      std::copy_n(a, D * D, out);
      return;
    }
    const Real *l = gradient.correction + 6 * i;
    for (int c = 0; c < D; ++c) {
      Real row[3] = {}, result[3];
      std::copy_n(a + D * c, D, row);
      multiplySymmetric(l, row, result);
      std::copy_n(result, D, out + D * c);
    }
  };

#pragma omp parallel
  {
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      Real moment[N][N] = {}, block[6] = {};
      // Trace of the gradient of v = x, times U: Gauss's theorem gives d U.
      Real enclosed = Real{0};
      const Real *l =
          Enclosed ? nullptr : gradient.correction + 6 * i;
      if (fluid.active[i]) {
        std::int64_t next = offsets[i];
        forEachFluidEdge(fluid, i, [&](std::int64_t, Real scale, const Real *y) {
          const std::int64_t e = next++;
          const Real square = inner<3>(y, y);
          const Real q = square > Real{0} ? -scale / square : Real{0};
          pair_[e] = q;
          Real yy[N];
          product<D>(y, y, yy);
          for (int p = 0; p < N; ++p)
            for (int c = 0; c <= p; ++c)
              moment[p][c] += q * yy[p] * yy[c];
          const Real k = Real{2} * kPair * q;
          block[0] += k * y[0] * y[0];
          block[1] += k * y[1] * y[1];
          block[2] += k * y[2] * y[2];
          block[3] += k * y[0] * y[1];
          block[4] += k * y[0] * y[2];
          block[5] += k * y[1] * y[2];
          if constexpr (Enclosed) {
            enclosed -= Real{0.5} * inner<D>(y, areas + 3 * e);
          } else {
            Real ly[3];
            multiplySymmetric(l, y, ly);
            enclosed -= fluid.volumes[i] * scale * inner<3>(y, ly);
          }
        });
        forEachFace(i, [&](const WallFace &face, Real area) {
          Real ln[3] = {face.normal[0], face.normal[1], face.normal[2]};
          if constexpr (!Enclosed)
            multiplySymmetric(l, face.normal, ln);
          enclosed += area * face.distance * inner<3>(face.normal, ln);
        });
        forEachWall(i, [&](const WallFace &, const Wall<D> &wall) {
          wall.addMoment(moment);
          const Real k = kPair / (wall.distance * wall.distance);
          const auto add = [&](Real value, const Real *a) {
            block[0] += value * a[0] * a[0];
            block[1] += value * a[1] * a[1];
            block[2] += value * a[2] * a[2];
            block[3] += value * a[0] * a[1];
            block[4] += value * a[0] * a[2];
            block[5] += value * a[1] * a[2];
          };
          add(k * wall.moment.nnnn, wall.normal);
          for (int t = 0; t < D - 1; ++t)
            add(k * wall.moment.nntt, wall.tangent[t]);
        });
      }
      // A thin filament or a few drops leave directions in which the correction
      // is bounded and the gradient too small. Its strain rate would not vanish
      // in rotation, so these elements keep Weiler's pair force alone, D = 0.
      const Real own = fluid.volumes[i];
      inverse_volume_[i] =
          Enclosed ? (enclosed > Real{0} ? D / enclosed : Real{0})
                   : (enclosed > Real{0.999} * D * own ? Real{1} / own : Real{0});
      Real *packed = moment_.data() + P * i;
      for (int p = 0; p < N; ++p)
        for (int q = 0; q <= p; ++q)
          *packed++ = moment[p][q];
      // Preconditioner: the inverse of 1 + dt nu times the pair force's block.
      for (Real &value : block)
        value *= strength;
      for (int c = 0; c < 3; ++c)
        block[c] += Real{1};
      Real *inverse = diagonal_.data() + 6 * i;
      const Real cxx = block[1] * block[2] - block[5] * block[5];
      const Real cxy = block[4] * block[5] - block[3] * block[2];
      const Real cxz = block[3] * block[5] - block[1] * block[4];
      const Real scale =
          Real{1} / (block[0] * cxx + block[3] * cxy + block[4] * cxz);
      inverse[0] = cxx * scale;
      inverse[1] = (block[0] * block[2] - block[4] * block[4]) * scale;
      inverse[2] = (block[0] * block[1] - block[3] * block[3]) * scale;
      inverse[3] = cxy * scale;
      inverse[4] = cxz * scale;
      inverse[5] = (block[3] * block[4] - block[0] * block[5]) * scale;
    }
  }

  const auto wallStress = [&](const WallFace &face, Real area,
                              const Real *stress, Real *out) {
    out[0] = out[1] = out[2] = Real{0};
    for (int a = 0; a < D; ++a)
      out[a] = area * inner<D>(stress + D * a, face.normal);
    slipping(face.normal, out);
  };

  // out = dt nu dE/dv / V, for resting walls or for the ones there are.
  const auto dissipate = [&](const std::vector<Real> &v, bool moving_walls,
                             std::vector<Real> &out) {
    const auto relative = [&](const WallFace &face, std::int64_t i, Real *e) {
      if (moving_walls)
        relativeToWall(fluid, face, v.data() + 3 * i, e);
      else
        std::copy_n(v.data() + 3 * i, 3, e);
    };
#pragma omp parallel
    {
      const ParticleRange range =
          neighborBalancedParticleRange(fluid.neighborhood, count);
      for (std::int64_t i = range.begin; i < range.end; ++i) {
        Real rate[N] = {}, sum[D * D] = {}, slope[D * D], strain[N];
        const Real *vi = v.data() + 3 * i;
        if (fluid.active[i]) {
#pragma omp simd reduction(+ : rate, sum)
          for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
            const std::int64_t j = static_cast<std::int64_t>(ids[e]);
            Real y[D], dv[D], yy[N];
            for (int c = 0; c < D; ++c) {
              y[c] = x[3 * i + c] - x[3 * j + c];
              dv[c] = vi[c] - v[3 * j + c];
            }
            product<D>(y, y, yy);
            const Real k = pair_[e] * inner<D>(y, dv);
            for (int p = 0; p < N; ++p)
              rate[p] += k * yy[p];
            const Real own = fluid.volumes[i] * pair_[e] * inner<D>(y, y);
            for (int a = 0; a < D; ++a)
              for (int b = 0; b < D; ++b)
                sum[D * a + b] += dv[a] * (Enclosed ? Real{-0.5} * areas[3 * e + b]
                                                    : own * y[b]);
          }
          forEachFace(i, [&](const WallFace &face, Real area) {
            Real e[3];
            for (int c = 0; c < 3; ++c)
              e[c] = vi[c] - (moving_walls ? face.velocity[c] : Real{0});
            slipping(face.normal, e);
            for (int a = 0; a < D; ++a)
              for (int b = 0; b < D; ++b)
                sum[D * a + b] += area * e[a] * face.normal[b];
          });
          forEachWall(i, [&](const WallFace &face, const Wall<D> &wall) {
            Real e[3];
            relative(face, i, e);
            wall.addRate(e, rate);
          });
        }
        const Real inverse = inverse_volume_[i];
        correct(i, sum, slope);
        for (int p = 0; p < N; ++p) {
          const int a = kRow<D>[p], b = kColumn<D>[p];
          strain[p] = inverse * (p < D ? slope[D * a + a]
                                       : (slope[D * a + b] + slope[D * b + a]) / kRoot2);
        }
        // dE/dD = 2 U D + (d + 2) V (C D - R)
        Real moved[N], tensor[D * D];
        multiplyPacked<N>(moment_.data() + P * i, strain, moved);
        for (int p = 0; p < N; ++p) {
          const int a = kRow<D>[p], b = kColumn<D>[p];
          const Real value =
              Real{2} * strain[p] +
              inverse * kPair * fluid.volumes[i] * (moved[p] - rate[p]);
          tensor[D * a + b] = tensor[D * b + a] = p < D ? value : value / kRoot2;
          strain_[N * i + p] = -kPair * strain[p];
        }
        correct(i, tensor, stress_.data() + D * D * i);
      }
#pragma omp barrier
      for (std::int64_t i = range.begin; i < range.end; ++i) {
        Real force[3] = {}, flow[D] = {};
        const Real *mine = strain_.data() + N * i;
        const Real *stress = stress_.data() + D * D * i;
        const Real *vi = v.data() + 3 * i;
        if (fluid.active[i]) {
          const Real *strains = strain_.data(), *stresses = stress_.data();
#pragma omp simd reduction(+ : force, flow)
          for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
            const std::int64_t j = static_cast<std::int64_t>(ids[e]);
            Real y[D], dv[D], yy[N];
            for (int c = 0; c < D; ++c) {
              y[c] = x[3 * i + c] - x[3 * j + c];
              dv[c] = vi[c] - v[3 * j + c];
            }
            product<D>(y, y, yy);
            Real k = Real{2} * kPair * inner<D>(y, dv);
            for (int p = 0; p < N; ++p)
              k += yy[p] * (mine[p] + strains[N * j + p]);
            k *= pair_[e];
            for (int c = 0; c < D; ++c)
              force[c] += k * y[c];
            const Real own = fluid.volumes[i] * pair_[e] * inner<D>(y, y);
            for (int a = 0; a < D; ++a)
              for (int b = 0; b < D; ++b)
                flow[a] += (stress[D * a + b] + stresses[D * D * j + D * a + b]) *
                           (Enclosed ? Real{-0.5} * areas[3 * e + b] : own * y[b]);
          }
          forEachFace(i, [&](const WallFace &face, Real area) {
            Real pull[3];
            wallStress(face, area, stress, pull);
            for (int a = 0; a < D; ++a)
              flow[a] += pull[a];
          });
          forEachWall(i, [&](const WallFace &face, const Wall<D> &wall) {
            Real e[3];
            relative(face, i, e);
            wall.addForce(e, mine, force);
          });
        }
        for (int a = 0; a < D; ++a)
          force[a] += flow[a] / fluid.volumes[i];
        for (int c = 0; c < 3; ++c)
          out[3 * i + c] = strength * force[c];
      }
    }
  };

  // Backward Euler: x + dt A x = -dt A u, where u is the velocity with all other
  // accelerations and x the change that viscosity makes to it. The residual is
  // -dt A (u + x) - x.
  double velocity_scale = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : velocity_scale)
  for (std::int64_t i = 0; i < count; ++i)
    for (int c = 0; c < 3; ++c) {
      const std::int64_t k = 3 * i + c;
      const Real u = fluid.velocities[k] + dt * accelerations[k];
      if (!fluid.active[i])
        velocity_change[k] = Real{0};
      predicted_[k] = u;
      direction_[k] = u + velocity_change[k];
      velocity_scale += static_cast<double>(fluid.volumes[i]) * u * u;
    }
  dissipate(direction_, true, residual_);
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < 3 * count; ++k)
    residual_[k] = -residual_[k] - velocity_change[k];
  // The error is relative to the change that is applied, x + r.
  const double tolerance = parameters.maximum_viscosity_error;
  const double roundoff = 16.0 * std::numeric_limits<Real>::epsilon();
  const auto converged = [&] {
    double error = 0.0, change = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : error, change)
    for (std::int64_t i = 0; i < count; ++i)
      for (int c = 0; c < 3; ++c) {
        const double r = residual_[3 * i + c];
        const double applied = velocity_change[3 * i + c] + r;
        error += fluid.volumes[i] * r * r;
        change += fluid.volumes[i] * applied * applied;
      }
    return error <= std::max(tolerance * tolerance * change,
                             roundoff * roundoff * velocity_scale);
  };
  const auto precondition = [&] {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
      const Real *m = diagonal_.data() + 6 * i, *r = residual_.data() + 3 * i;
      Real *z = preconditioned_.data() + 3 * i;
      z[0] = m[0] * r[0] + m[3] * r[1] + m[4] * r[2];
      z[1] = m[3] * r[0] + m[1] * r[1] + m[5] * r[2];
      z[2] = m[4] * r[0] + m[5] * r[1] + m[2] * r[2];
    }
  };
  std::int64_t iteration = 0;
  double rho = 0.0;
  while (iteration < parameters.maximum_viscosity_iterations && !converged()) {
    precondition();
    const double next = dot(residual_, preconditioned_, fluid);
    const Real beta = iteration > 0 ? static_cast<Real>(next / rho) : Real{0};
    rho = next;
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k)
      direction_[k] = preconditioned_[k] + beta * direction_[k];
    dissipate(direction_, false, product_);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k)
      product_[k] += direction_[k];
    const double curvature = dot(direction_, product_, fluid);
    if (!(curvature > 0.0))
      break;
    const Real alpha = static_cast<Real>(rho / curvature);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0; k < 3 * count; ++k) {
      velocity_change[k] += alpha * direction_[k];
      residual_[k] -= alpha * product_[k];
    }
    ++iteration;
  }

  // Apply the forces at the velocity u + x, which are -A (u + x) = (x + r) / dt
  // with the residual r. Unlike x itself they are pairwise opposite, so momentum
  // is conserved to round-off however early the iteration stops.
  const Real inverse_dt = Real{1} / dt;
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < 3 * count; ++k) {
    accelerations[k] += inverse_dt * (velocity_change[k] + residual_[k]);
    predicted_[k] += velocity_change[k];
  }

  if (fluid.body_force == nullptr || fluid.body_torque == nullptr ||
      fluid.body_dynamic == nullptr ||
      std::none_of(fluid.body_dynamic,
                   fluid.body_dynamic + fluid.boundary_body_count,
                   [](auto dynamic) { return dynamic; }))
    return iteration;
  dissipate(predicted_, true, product_); // for the stresses
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (!fluid.active[i])
      continue;
    const auto react = [&](const WallFace &face, Real *force) {
      Real arm[3], torque[3];
      const Real *center = fluid.body_position + 3 * face.body;
      for (int c = 0; c < 3; ++c) {
        force[c] *= parameters.viscosity * fluid.density0;
        arm[c] = fluid.positions[3 * i + c] - face.distance * face.normal[c] -
                 center[c];
      }
      Wall<D>::cross(arm, force, torque);
      const std::int64_t base =
          fluid.bodyForceBase(face.body, omp_get_thread_num());
      for (int c = 0; c < 3; ++c) {
        fluid.body_force[base + c] += force[c];
        fluid.body_torque[base + c] += torque[c];
      }
    };
    forEachFace(i, [&](const WallFace &face, Real area) {
      if (!fluid.body_dynamic[face.body])
        return;
      Real force[3];
      wallStress(face, area, stress_.data() + D * D * i, force);
      react(face, force);
    });
    forEachWall(i, [&](const WallFace &face, const Wall<D> &wall) {
      if (!fluid.body_dynamic[face.body])
        return;
      Real e[3], force[3] = {};
      relativeToWall(fluid, face, predicted_.data() + 3 * i, e);
      wall.addForce(e, strain_.data() + N * i, force);
      for (Real &c : force)
        c *= fluid.volumes[i];
      react(face, force);
    });
  }
  return iteration;
}

std::int64_t CorrectedWeiler::apply(const FluidModelView &fluid,
                                    const SimulationParameters &parameters,
                                    Real dt, Real *accelerations,
                                    Real *velocity_change) {
  if (fluid.active_count == 0 || !(parameters.viscosity > Real{0}) ||
      !(dt > Real{0}))
    return 0;
  // Between walls the gradient comes with face areas.
  const bool enclosed = fluid.linear_gradient->edge_area != nullptr;
  const auto run = fluid.sim2d ? (enclosed ? &CorrectedWeiler::solve<2, true>
                                           : &CorrectedWeiler::solve<2, false>)
                               : (enclosed ? &CorrectedWeiler::solve<3, true>
                                           : &CorrectedWeiler::solve<3, false>);
  return (this->*run)(fluid, parameters, dt, accelerations, velocity_change);
}

} // namespace hagelslag
