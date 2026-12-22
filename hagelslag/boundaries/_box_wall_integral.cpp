#include "hagelslag/boundaries/_box_wall_integral.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

namespace hagelslag {

Real g_wall_table_3d[kWallTableNodes * kWallTableNodes * kWallTableNodes];
Real g_wall_table_2d[kWallTableNodes * kWallTableNodes];

namespace {

// The solver fixes the support radius at two particle spacings.
constexpr double kSpacing = 0.5; // particle spacing / support radius

// Cubic spline with support radius 1, without the normalisation.
double shape(double q) {
  if (q >= 1.0)
    return 0.0;
  if (q <= 0.5)
    return 6.0 * q * q * q - 6.0 * q * q + 1.0;
  const double rest = 1.0 - q;
  return 2.0 * rest * rest * rest;
}

// One axis of the wall, as weights on abscissae |y| (the kernel is even).
//
// The fluid side of a density sum is a particle sum, so the wall side has to be
// one too: "the part beyond the plane y = a" means the lattice points
// a + (k + 1/2) spacing, as if the fluid lattice continued into the solid. For
// a plane on the far side of the particle the same set is described as the
// whole line minus the points on the other side, which makes
// T(a) + T(-a) = integral exactly. A smooth step joins the two descriptions.
struct AxisRule {
  std::vector<double> abscissa;
  std::vector<double> weight; // [node][abscissa]
};

AxisRule axisRule() {
  constexpr int nodes = kWallTableNodes;
  constexpr int half = kWallTableIntervals / 2; // lattice points are m / half
  constexpr int cells = 32;
  const double point[4] = {-0.8611363115940526, -0.3399810435848563,
                           0.3399810435848563, 0.8611363115940526};
  const double gauss[4] = {0.3478548451374538, 0.6521451548625461,
                           0.6521451548625461, 0.3478548451374538};
  AxisRule rule;
  for (int m = 0; m <= half; ++m)
    rule.abscissa.push_back(static_cast<double>(m) / half);
  for (int cell = 0; cell < cells; ++cell)
    for (int k = 0; k < 4; ++k)
      rule.abscissa.push_back((cell + 0.5 * (1.0 + point[k])) / cells);
  const std::size_t count = rule.abscissa.size();
  rule.weight.assign(nodes * count, 0.0);
  for (int node = 0; node < nodes; ++node) {
    double *row = rule.weight.data() + node * count;
    const double a = -1.0 + static_cast<double>(node) / half;
    const double t =
        std::min(std::max((a + 0.5 * kSpacing) / kSpacing, 0.0), 1.0);
    const double blend = t * t * t * (10.0 + t * (6.0 * t - 15.0));
    const auto addLattice = [&](double plane, double scale) {
      for (double y = plane + 0.5 * kSpacing; y < 1.0; y += kSpacing)
        row[std::lround(std::abs(y) * half)] += scale * kSpacing;
    };
    addLattice(a, blend);
    addLattice(-a, blend - 1.0);
    for (std::size_t q = half + 1; q < count; ++q) {
      const std::size_t k = q - (half + 1);
      // Twice the integral over [0, 1] is the integral over the line.
      row[q] += (1.0 - blend) * gauss[k % 4] / cells;
    }
  }
  return rule;
}

// Applies the axis rule to every axis of the kernel: a tensor contraction, one
// axis at a time. Node (i, j, k) is the wall sum for planes (a_i, a_j, a_k).
template <int Dimension> std::vector<double> cornerSums() {
  constexpr int nodes = kWallTableNodes;
  const AxisRule rule = axisRule();
  const std::size_t count = rule.abscissa.size();
  const double normalisation =
      Dimension == 3 ? 8.0 / 3.14159265358979323846
                     : 40.0 / (7.0 * 3.14159265358979323846);
  std::size_t size = 1;
  for (int axis = 0; axis < Dimension; ++axis)
    size *= count;
  std::vector<double> values(size);
  for (std::size_t index = 0; index < size; ++index) {
    double squared = 0.0;
    std::size_t rest = index;
    for (int axis = 0; axis < Dimension; ++axis, rest /= count)
      squared += rule.abscissa[rest % count] * rule.abscissa[rest % count];
    values[index] = normalisation * shape(std::sqrt(squared));
  }
  std::size_t stride = 1;
  for (int axis = 0; axis < Dimension; ++axis, stride *= nodes) {
    const std::size_t outer = values.size() / (stride * count);
    std::vector<double> next(stride * nodes * outer, 0.0);
    for (std::size_t o = 0; o < outer; ++o) {
      for (int node = 0; node < nodes; ++node) {
        double *target = next.data() + stride * (node + nodes * o);
        for (std::size_t q = 0; q < count; ++q) {
          const double weight = rule.weight[node * count + q];
          if (weight == 0.0)
            continue;
          const double *source = values.data() + stride * (q + count * o);
          for (std::size_t i = 0; i < stride; ++i)
            target[i] += weight * source[i];
        }
      }
    }
    values.swap(next);
  }
  return values;
}

// Turns samples into the coefficients of the interpolating cubic B-spline with
// zero end slopes, one axis at a time (tridiagonal solve per grid line).
void toSplineCoefficients(std::vector<double> &table, int dimension) {
  constexpr int nodes = kWallTableNodes;
  std::size_t stride = 1;
  for (int axis = 0; axis < dimension; ++axis, stride *= nodes) {
    for (std::size_t start = 0; start < table.size(); ++start) {
      if ((start / stride) % nodes != 0)
        continue;
      double upper[nodes], value[nodes];
      upper[0] = 0.5;
      value[0] = 1.5 * table[start];
      for (int i = 1; i < nodes; ++i) {
        const double below = i == nodes - 1 ? 2.0 : 1.0;
        const double pivot = 4.0 - below * upper[i - 1];
        upper[i] = 1.0 / pivot;
        value[i] =
            (6.0 * table[start + i * stride] - below * value[i - 1]) / pivot;
      }
      table[start + (nodes - 1) * stride] = value[nodes - 1];
      for (int i = nodes - 2; i >= 0; --i)
        table[start + i * stride] =
            value[i] - upper[i] * table[start + (i + 1) * stride];
    }
  }
}

} // namespace

void buildBoxWallTables() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::vector<double> volume = cornerSums<3>();
    toSplineCoefficients(volume, 3);
    for (std::size_t index = 0; index < volume.size(); ++index)
      g_wall_table_3d[index] = static_cast<Real>(volume[index]);
    std::vector<double> area = cornerSums<2>();
    toSplineCoefficients(area, 2);
    for (std::size_t index = 0; index < area.size(); ++index)
      g_wall_table_2d[index] = static_cast<Real>(area[index]);
  });
}

} // namespace hagelslag
