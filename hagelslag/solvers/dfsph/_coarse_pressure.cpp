#include "hagelslag/solvers/dfsph/_coarse_pressure.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {
namespace {

// Spacing of the grid in support radii. A neighbour is at most half a cell away,
// so the functions around an element belong to three nodes per direction.
constexpr Real kSpacing = Real{2};
constexpr int kReach = 3;
// The corners of a cell in a block of kReach nodes per direction.
constexpr int kCornerSlot[8] = {0, 1, 3, 4, 9, 10, 12, 13};

} // namespace

void CoarsePressure::update(const FluidModelView &fluid,
                            const CorrectedProjection::Operator &matrix,
                            const std::uint8_t *member) {
  outdated_ = false;
  first_iterations_ = -1;
  if (fluid.sim2d)
    assemble<2>(fluid, matrix, member);
  else
    assemble<3>(fluid, matrix, member);
  factorise();
}

template <int Dimension>
void CoarsePressure::assemble(const FluidModelView &fluid,
                              const CorrectedProjection::Operator &matrix,
                              const std::uint8_t *member) {
  constexpr int D = Dimension, C = 1 << D;
  constexpr int B = D == 2 ? kReach * kReach : kReach * kReach * kReach;
  corners_ = C;
  const std::int64_t count = fluid.active_count;
  const Real spacing = kSpacing * fluid.support_radius;
  const Real *x = fluid.positions;
  node_.resize(C * count);
  weight_.resize(C * count);
  cell_.resize(D * count);
  size_ = 0;
  Real low[D], high[D];
  for (int c = 0; c < D; ++c) {
    Real least = std::numeric_limits<Real>::max(), most = -least;
#pragma omp parallel for schedule(static) reduction(min : least)               \
    reduction(max : most)
    for (std::int64_t i = 0; i < count; ++i) {
      if (!member[i])
        continue;
      least = std::min(least, x[3 * i + c]);
      most = std::max(most, x[3 * i + c]);
    }
    low[c] = least;
    high[c] = most;
  }
  if (!(low[0] <= high[0])) {
    std::fill(node_.begin(), node_.end(), -1);
    return;
  }
  // Number the nodes along the shortest direction first: a narrow matrix.
  int axis[D];
  for (int c = 0; c < D; ++c)
    axis[c] = c;
  std::stable_sort(axis, axis + D, [&](int a, int b) {
    return high[a] - low[a] < high[b] - low[b];
  });
  std::int64_t stride[D], nodes = 1;
  for (int k = 0; k < D; ++k) {
    stride[axis[k]] = nodes;
    nodes *=
        static_cast<std::int64_t>((high[axis[k]] - low[axis[k]]) / spacing) + 2;
  }
  std::vector<std::int32_t> number(nodes, -1);
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    std::int64_t base = 0;
    Real t[D];
    for (int c = 0; c < D; ++c) {
      const Real place = (x[3 * i + c] - low[c]) / spacing;
      const Real cell = std::floor(place);
      t[c] = place - cell;
      cell_[D * i + c] = static_cast<std::int32_t>(cell);
      base += stride[c] * static_cast<std::int64_t>(cell);
    }
    for (int k = 0; k < C; ++k) {
      Real w = Real{1};
      std::int64_t node = base;
      for (int c = 0; c < D; ++c) {
        const bool upper = (k >> c) & 1;
        w *= upper ? t[c] : Real{1} - t[c];
        node += upper ? stride[c] : 0;
      }
      node_[C * i + k] = member[i] ? static_cast<std::int32_t>(node) : -1;
      weight_[C * i + k] = member[i] ? w : Real{0};
      if (member[i]) {
#pragma omp atomic write
        number[node] = 0;
      }
    }
  }
  for (std::int32_t &n : number)
    if (n == 0)
      n = static_cast<std::int32_t>(size_++);
#pragma omp parallel for schedule(static)
  for (std::int64_t k = 0; k < C * count; ++k)
    if (node_[k] >= 0)
      node_[k] = number[node_[k]];

  // Row a of the matrix starts at the lowest node within reach of a.
  first_.resize(size_);
  row_.resize(size_ + 1);
  row_[0] = 0;
  std::int64_t slot_stride[D];
  std::int64_t reach = 0;
  for (int c = 0, s = 1; c < D; ++c, s *= kReach) {
    slot_stride[c] = s;
    reach += (kReach - 1) * stride[c];
  }
  std::int64_t lowest = 0;
  for (std::int64_t n = 0; n < nodes; ++n) {
    if (number[n] < 0)
      continue;
    while (lowest < n - reach || number[lowest] < 0)
      ++lowest;
    const std::int64_t a = number[n];
    first_[a] = number[lowest];
    row_[a + 1] = row_[a] + a - first_[a] + 1;
  }

  // (D^T phi_a)_i for the nodes a around element i, then their products.
  matrix_.assign(row_[size_], 0.0);
  const std::int64_t *offsets = fluid.neighborhood.fluid_neighbor_offsets;
  const unsigned int *ids = fluid.neighborhood.fluid_neighbor_indices;
  std::vector<std::vector<double>> parts(omp_get_max_threads());
#pragma omp parallel
  {
    std::vector<double> &part = parts[omp_get_thread_num()];
    part.assign(matrix_.size(), 0.0);
    // Elements whose nodes are the same, neighbours in memory for the most part,
    // add to one dense block before it goes to its place in the matrix.
    std::int32_t corner[D]; // lowest node within reach
    double products[B][B] = {};
    bool filled = false;
    const auto flush = [&] {
      std::int64_t node[B];
      for (int k = 0; k < B && filled; ++k) {
        std::int64_t n = 0;
        for (int c = 0; c < D; ++c)
          n += stride[c] * (corner[c] + (k / slot_stride[c]) % kReach);
        node[k] = products[k][k] > 0.0 ? number[n] : -1;
      }
      for (int a = 0; a < B && filled; ++a)
        for (int b = 0; b < B; ++b)
          if (node[b] >= 0 && node[a] >= node[b])
            part[row_[node[a]] + node[b] - first_[node[a]]] += products[a][b];
      std::fill_n(&products[0][0], B * B, 0.0);
      filled = false;
    };
    const ParticleRange range =
        neighborBalancedParticleRange(fluid.neighborhood, count);
    for (std::int64_t i = range.begin; i < range.end; ++i) {
      if (!fluid.active[i])
        continue;
      std::int32_t mine[D];
      for (int c = 0; c < D; ++c)
        mine[c] = static_cast<std::int32_t>(
            std::floor((x[3 * i + c] - low[c]) / spacing - Real{0.5}));
      if (filled && !std::equal(mine, mine + D, corner))
        flush();
      std::copy_n(mine, D, corner);
      // By cell first, which keeps the corners of one contiguous.
      Real cells[C][D][C] = {};
      const auto add = [&](std::int64_t j, const Real *push) {
        int cell = 0;
        for (int c = 0; c < D; ++c)
          cell |= (cell_[D * j + c] > corner[c] ? 1 : 0) << c;
        const Real *w = weight_.data() + C * j;
        for (int c = 0; c < D; ++c)
#pragma omp simd
          for (int k = 0; k < C; ++k)
            cells[cell][c][k] += w[k] * push[c];
      };
      Real push[3];
      if (member[i]) {
        matrix.ownResponse(i, push);
        add(i, push);
      }
      for (std::int64_t e = offsets[i]; e < offsets[i + 1]; ++e) {
        const std::int64_t j = static_cast<std::int64_t>(ids[e]);
        if (!member[j])
          continue;
        matrix.neighborResponse(i, j, e, push);
        add(j, push);
      }
      Real block[D][B] = {};
      for (int cell = 0; cell < C; ++cell)
        for (int c = 0; c < D; ++c)
          for (int k = 0; k < C; ++k)
            block[c][kCornerSlot[cell] + kCornerSlot[k]] += cells[cell][c][k];
      filled = true;
      for (int c = 0; c < D; ++c)
        for (int a = 0; a < B; ++a) {
          const double factor =
              static_cast<double>(fluid.volumes[i]) * block[c][a];
#pragma omp simd
          for (int b = 0; b < B; ++b)
            products[a][b] += factor * block[c][b];
        }
    }
    flush();
#pragma omp barrier
#pragma omp for schedule(static)
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(matrix_.size()); ++k)
      for (const std::vector<double> &other : parts)
        if (!other.empty())
          matrix_[k] += other[k];
  }
}

// In place Cholesky factorisation. A node whose pivot vanishes, because its
// function is a combination of others, is left out.
void CoarsePressure::factorise() {
  constexpr double kDependent = 1.0e-6;
  for (std::int64_t a = 0; a < size_; ++a) {
    double *ra = matrix_.data() + row_[a] - first_[a];
    const double diagonal = ra[a];
    for (std::int64_t b = first_[a]; b < a; ++b) {
      const double *rb = matrix_.data() + row_[b] - first_[b];
      double sum = ra[b];
#pragma omp simd reduction(+ : sum)
      for (std::int64_t k = std::max(first_[a], first_[b]); k < b; ++k)
        sum -= ra[k] * rb[k];
      ra[b] = rb[b] > 0.0 ? sum / rb[b] : 0.0;
    }
    double pivot = diagonal;
#pragma omp simd reduction(+ : pivot)
    for (std::int64_t k = first_[a]; k < a; ++k)
      pivot -= ra[k] * ra[k];
    ra[a] = pivot > kDependent * diagonal ? std::sqrt(pivot) : 0.0;
  }
}

void CoarsePressure::add(const FluidModelView &fluid, const Real *scale,
                         const std::uint8_t *free, const Real *residual,
                         Real *out) {
  if (size_ == 0)
    return;
  const std::int64_t count = fluid.active_count;
  value_.assign(size_, 0.0);
  for (std::int64_t i = 0; i < count; ++i) {
    if (!free[i] || node_[corners_ * i] < 0)
      continue;
    const double r = static_cast<double>(fluid.volumes[i]) * residual[i] / scale[i];
    for (int k = 0; k < corners_; ++k)
      value_[node_[corners_ * i + k]] += weight_[corners_ * i + k] * r;
  }
  for (std::int64_t a = 0; a < size_; ++a) {
    const double *ra = matrix_.data() + row_[a] - first_[a];
    double sum = value_[a];
    for (std::int64_t b = first_[a]; b < a; ++b)
      sum -= ra[b] * value_[b];
    value_[a] = ra[a] > 0.0 ? sum / ra[a] : 0.0;
  }
  for (std::int64_t a = size_ - 1; a >= 0; --a) {
    const double *ra = matrix_.data() + row_[a] - first_[a];
    value_[a] = ra[a] > 0.0 ? value_[a] / ra[a] : 0.0;
    for (std::int64_t b = first_[a]; b < a; ++b)
      value_[b] -= ra[b] * value_[a];
  }
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (!free[i] || node_[corners_ * i] < 0)
      continue;
    double sum = 0.0;
    for (int k = 0; k < corners_; ++k)
      sum += weight_[corners_ * i + k] * value_[node_[corners_ * i + k]];
    out[i] += static_cast<Real>(sum / scale[i]);
  }
}

} // namespace hagelslag
