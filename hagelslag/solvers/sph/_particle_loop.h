#pragma once

// One definition of "how a stage walks the particle array".
//
// Every SPH stage in this codebase -- the density gather, the DFSPH factor and
// its two projection solves, and each viscosity model -- is written once
// against a *loop policy* and then instantiated twice: once with a parallel
// policy for the forward solve, and once with a serial policy for the
// differentiable replay, where Enzyme needs a single-threaded trace with a
// deterministic summation order.
//
// That pattern is the reason a new model can be added without touching the
// time step, so it stays. What had accumulated was five private copies of it:
// `ParallelLoop`/`DifferentiableLoop` in three viscosity models and
// `ParallelParticleLoop`/`DifferentiableParticleLoop` in two more places, with
// two naming conventions, three different chunk sizes and two different
// callback arities. They are collected here so a stage picks a policy instead
// of declaring one, and so the fusion machinery below has a single place to
// hook into.
//
// The three call shapes are kept distinct because they mean different things:
//
//   gather(fluid, fn)      -- neighbour-gathering work, balanced by CSR edge
//                             count (see neighborBalancedParticleRange). Use
//                             for anything that walks neighbour lists.
//   uniform(count, fn)     -- per-particle work with no neighbour traversal,
//                             where a flat static split is already balanced.
//   particles(count, fn)   -- as uniform, but with a tunable chunk. Kept for
//                             the viscosity models, whose per-particle cost is
//                             dominated by boundary samples rather than by
//                             fluid edges, so the edge-count balance is the
//                             wrong model for them.
//
// Every callback is invoked as fn(particle, thread). Call sites that do not
// need the thread index take it and ignore it; this keeps one arity across all
// policies rather than the two that had grown up.

#include <cmath>
#include <cstdint>

#include <omp.h>

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_parallel.h"

namespace hagelslag {

// Default chunk for `particles`. 256 was the value the Weiler model had
// settled on; the others used the compiler default. Making it explicit and
// shared costs nothing and removes an unexplained difference between models.
inline constexpr std::int64_t kParticleChunk = 256;

// Forward, multi-threaded execution.
struct ParallelParticleLoop {
  static constexpr bool parallel = true;

  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
#pragma omp parallel firstprivate(fluid)
    {
      const int thread = omp_get_thread_num();
      const ParticleRange range = neighborBalancedParticleRange(
          fluid.neighborhood, fluid.active_count);
      for (std::int64_t particle = range.begin; particle < range.end;
           ++particle)
        operation(particle, thread);
    }
  }

  template <typename Operation>
  void uniform(std::int64_t count, const Operation &operation) const {
#pragma omp parallel for schedule(static)
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle, omp_get_thread_num());
  }

  template <typename Operation>
  void particles(std::int64_t count, const Operation &operation) const {
#pragma omp parallel for schedule(static, kParticleChunk)
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle, omp_get_thread_num());
  }

  // Convergence measure for the iterative viscosity models. It lives on the
  // policy because the replay needs the serial summation order, not because
  // the arithmetic differs.
  Real absoluteSum(const Real *values, std::int64_t count) const {
    Real sum = Real{0};
#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (std::int64_t index = 0; index < count; ++index)
      sum += std::fabs(values[index]);
    return sum;
  }
};

// Replay execution for the differentiable path: serial, so Enzyme sees one
// trace and the summation order is reproducible. Thread index is always 0,
// which is what per-thread scratch buffers index with during replay.
struct DifferentiableParticleLoop {
  static constexpr bool parallel = false;

  template <typename Operation>
  void gather(const FluidModelView &fluid, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < fluid.active_count; ++particle)
      operation(particle, 0);
  }

  template <typename Operation>
  void uniform(std::int64_t count, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle, 0);
  }

  template <typename Operation>
  void particles(std::int64_t count, const Operation &operation) const {
    for (std::int64_t particle = 0; particle < count; ++particle)
      operation(particle, 0);
  }

  Real absoluteSum(const Real *values, std::int64_t count) const {
    Real sum = Real{0};
    for (std::int64_t index = 0; index < count; ++index)
      sum += std::fabs(values[index]);
    return sum;
  }
};

} // namespace hagelslag
