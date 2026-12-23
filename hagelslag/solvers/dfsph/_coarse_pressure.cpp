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
  cell_.assign(count, -1);
  weight_.resize(C * count);
  std::vector<std::int64_t> place(D * count), key(count, -1);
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
  if (!(low[0] <= high[0]))
    return;
  // A node has the key sum_c stride_c place_c, with the shortest direction
  // first: numbered in this order the matrix is narrow. Only cells with fluid
  // in them are stored, however far apart they are.
  int axis[D];
  for (int c = 0; c < D; ++c)
    axis[c] = c;
  std::stable_sort(axis, axis + D, [&](int a, int b) {
    return high[a] - low[a] < high[b] - low[b];
  });
  std::int64_t stride[D], extent = 1;
  for (int k = 0; k < D; ++k) {
    stride[axis[k]] = extent;
    extent *=
        static_cast<std::int64_t>((high[axis[k]] - low[axis[k]]) / spacing) + 2;
  }
  const auto cornerKey = [&](std::int64_t base, int k) {
    for (int c = 0; c < D; ++c)
      base += ((k >> c) & 1) * stride[c];
    return base;
  };
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i) {
    if (!member[i])
      continue;
    Real t[D];
    key[i] = 0;
    for (int c = 0; c < D; ++c) {
      const Real at = (x[3 * i + c] - low[c]) / spacing;
      const Real cell = std::floor(at);
      t[c] = at - cell;
      place[D * i + c] = static_cast<std::int64_t>(cell);
      key[i] += stride[c] * place[D * i + c];
    }
    for (int k = 0; k < C; ++k) {
      Real w = Real{1};
      for (int c = 0; c < D; ++c)
        w *= (k >> c) & 1 ? t[c] : Real{1} - t[c];
      weight_[C * i + k] = w;
    }
  }
  const auto sortUnique = [](std::vector<std::int64_t> &values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
  };
  const auto find = [](const std::vector<std::int64_t> &values,
                       std::int64_t value) {
    return static_cast<std::int32_t>(
        std::lower_bound(values.begin(), values.end(), value) - values.begin());
  };
  std::vector<std::int64_t> cells, nodes;
  for (std::int64_t i = 0; i < count; ++i)
    if (key[i] >= 0 && (cells.empty() || key[i] != cells.back()))
      cells.push_back(key[i]);
  sortUnique(cells);
  for (const std::int64_t base : cells)
    for (int k = 0; k < C; ++k)
      nodes.push_back(cornerKey(base, k));
  sortUnique(nodes);
  size_ = static_cast<std::int64_t>(nodes.size());
  node_.resize(C * cells.size());
  for (std::size_t cell = 0; cell < cells.size(); ++cell)
    for (int k = 0; k < C; ++k)
      node_[C * cell + k] = find(nodes, cornerKey(cells[cell], k));
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < count; ++i)
    if (key[i] >= 0)
      cell_[i] = find(cells, key[i]);

  // Row a of the matrix starts at the lowest node within reach of a.
  std::int64_t slot_stride[D], reach = 0;
  for (int c = 0, power = 1; c < D; ++c, power *= kReach) {
    slot_stride[c] = power;
    reach += (kReach - 1) * stride[c];
  }
  first_.resize(size_);
  row_.resize(size_ + 1);
  row_[0] = 0;
  for (std::int64_t a = 0, lowest = 0; a < size_; ++a) {
    while (nodes[lowest] < nodes[a] - reach)
      ++lowest;
    first_[a] = lowest;
    row_[a + 1] = row_[a] + a - lowest + 1;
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
    std::int64_t corner[D]; // lowest node within reach
    double products[B][B] = {};
    bool filled = false;
    const auto flush = [&] {
      std::int64_t node[B];
      for (int k = 0; k < B && filled; ++k) {
        std::int64_t n = 0;
        for (int c = 0; c < D; ++c)
          n += stride[c] * (corner[c] + (k / slot_stride[c]) % kReach);
        node[k] = products[k][k] > 0.0 ? find(nodes, n) : -1;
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
      std::int64_t mine[D];
      for (int c = 0; c < D; ++c)
        mine[c] = static_cast<std::int64_t>(
            std::floor((x[3 * i + c] - low[c]) / spacing - Real{0.5}));
      if (filled && !std::equal(mine, mine + D, corner))
        flush();
      std::copy_n(mine, D, corner);
      // By cell first, which keeps the corners of one contiguous.
      Real cells[C][D][C] = {};
      const auto add = [&](std::int64_t j, const Real *push) {
        int cell = 0;
        for (int c = 0; c < D; ++c)
          cell |= (place[D * j + c] > corner[c] ? 1 : 0) << c;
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
// function is a combination of others, is left out. The rows of a block need
// only finished rows for the columns before the block, so they go in parallel.
void CoarsePressure::factorise() {
  constexpr double kDependent = 1.0e-6;
  constexpr std::int64_t kBlock = 32;
  const auto eliminate = [&](std::int64_t a, std::int64_t begin,
                             std::int64_t end) {
    double *ra = matrix_.data() + row_[a] - first_[a];
    for (std::int64_t b = std::max(first_[a], begin); b < end; ++b) {
      const double *rb = matrix_.data() + row_[b] - first_[b];
      double sum = ra[b];
#pragma omp simd reduction(+ : sum)
      for (std::int64_t k = std::max(first_[a], first_[b]); k < b; ++k)
        sum -= ra[k] * rb[k];
      ra[b] = rb[b] > 0.0 ? sum / rb[b] : 0.0;
    }
  };
#pragma omp parallel
  for (std::int64_t start = 0; start < size_; start += kBlock) {
    const std::int64_t stop = std::min(start + kBlock, size_);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a = start; a < stop; ++a)
      eliminate(a, 0, start);
#pragma omp single
    for (std::int64_t a = start; a < stop; ++a) {
      eliminate(a, start, a);
      double *ra = matrix_.data() + row_[a] - first_[a];
      const double diagonal = ra[a];
      double pivot = diagonal;
#pragma omp simd reduction(+ : pivot)
      for (std::int64_t k = first_[a]; k < a; ++k)
        pivot -= ra[k] * ra[k];
      ra[a] = pivot > kDependent * diagonal ? std::sqrt(pivot) : 0.0;
    }
  }
}

void CoarsePressure::add(const FluidModelView &fluid, const Real *scale,
                         const std::uint8_t *free, const Real *residual,
                         Real *out) {
  if (size_ == 0)
    return;
  const std::int64_t count = fluid.active_count;
  value_.assign(size_, 0.0);
#pragma omp parallel
  {
    std::vector<double> part(size_, 0.0);
#pragma omp for schedule(static) nowait
    for (std::int64_t i = 0; i < count; ++i) {
      if (!free[i] || cell_[i] < 0)
        continue;
      const double r =
          static_cast<double>(fluid.volumes[i]) * residual[i] / scale[i];
      const std::int32_t *node = node_.data() + corners_ * cell_[i];
      for (int k = 0; k < corners_; ++k)
        part[node[k]] += weight_[corners_ * i + k] * r;
    }
#pragma omp critical
    for (std::int64_t a = 0; a < size_; ++a)
      value_[a] += part[a];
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
    if (!free[i] || cell_[i] < 0)
      continue;
    const std::int32_t *node = node_.data() + corners_ * cell_[i];
    double sum = 0.0;
    for (int k = 0; k < corners_; ++k)
      sum += weight_[corners_ * i + k] * value_[node[k]];
    out[i] += static_cast<Real>(sum / scale[i]);
  }
}

} // namespace hagelslag
