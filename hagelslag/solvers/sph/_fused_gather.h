#pragma once

// Composing neighbour-gathering stages into one traversal of the CSR rows.
//
// Why this exists
// ---------------
// At 125k particles one pass over the fluid neighbour lists streams ~52 MB of
// edge payload and pulls ~105 MB of scattered neighbour positions, and a step
// performs roughly seventeen such passes. The solver already runs at ~85% of
// this machine's peak DRAM bandwidth (docs/performance_scaling.md), so the only
// remaining way to make a stage faster is to touch fewer bytes. Two stages that
// walk the *same* neighbour rows can share one traversal and pay the gather
// once.
//
// What this is not
// ----------------
// It is deliberately not a hand-written kernel that computes density and the
// DFSPH factor together. That would hardcode one combination and force the next
// model that wants to join the traversal to edit it. Here a stage is an
// independent object with begin/edge/finish hooks, `fusedGather` runs any
// number of them over a single walk, and the stages stay separately written,
// separately tested, and individually usable in their own unfused passes. The
// unfused entry points are kept and still work; fusion is an optimisation a
// caller opts into, never the only way to run a stage.
//
// When stages may share a traversal
// ---------------------------------
// Only when no stage reads a value another stage in the same group writes for a
// *different* particle. Two rules follow, and they are correctness
// requirements rather than tuning knobs:
//
//   1. A stage that reads neighbour j's copy of something an earlier stage
//      wrote for particle i cannot be fused with it. This is why the two passes
//      inside a DFSPH Jacobi iteration must stay apart: the second reads
//      `pressure_acceleration[j]` for neighbours j that the first writes. The
//      barrier between them is load-bearing.
//
//   2. Stages that touch only particle i's own outputs may be fused, and then
//      they run in tuple order within each particle, so a later stage in the
//      tuple may read what an earlier one wrote *for that same particle*.
//      Density writes particle i's boundary gradient slots and the DFSPH factor
//      reads exactly those slots for the same i, which is why that pair is
//      legal in this order and only in this order.
//
// Each call site states which rule it is relying on.

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

#include "hagelslag/solvers/sph/_fluid_model.h"
#include "hagelslag/solvers/sph/_particle_loop.h"

namespace hagelslag {

// A gather stage implements, for one fluid particle i:
//
//   Accumulator begin(fluid, i)
//   void edge(fluid, i, j, edge, dx, accumulator)
//   void finish(fluid, i, thread, accumulator)
//
// `dx` (= x_i - x_j) and `edge` (the index into the CSR arrays) are passed in
// because recomputing them is exactly what fusion exists to avoid.
template <typename Loop, typename... Stages>
void fusedGather(const FluidModelView &fluid, const Loop &loop,
                 std::tuple<Stages...> stages) {
  constexpr std::size_t kStageCount = sizeof...(Stages);
  loop.gather(fluid, [&](std::int64_t i, int thread) {
    const std::int64_t row_begin = fluid.neighborhood.fluid_neighbor_offsets[i];
    const std::int64_t row_end =
        fluid.neighborhood.fluid_neighbor_offsets[i + 1];
    const unsigned int *indices =
        fluid.neighborhood.fluid_neighbor_indices + row_begin;
    const Real xi = fluid.positions[3 * i + 0];
    const Real yi = fluid.positions[3 * i + 1];
    const Real zi = fluid.positions[3 * i + 2];

    // Stage s owns accumulator s. The two tuples are always walked in lockstep
    // by index; nesting two parameter packs would form the cartesian product
    // and hand every stage every other stage's accumulator.
    auto accumulators = [&]<std::size_t... S>(std::index_sequence<S...>) {
      return std::make_tuple(std::get<S>(stages).begin(fluid, i)...);
    }(std::make_index_sequence<kStageCount>{});

    for (std::int64_t k = 0, n = row_end - row_begin; k < n; ++k) {
      const std::int64_t j = static_cast<std::int64_t>(indices[k]);
      // Formed once and shared by every stage. These three scattered loads --
      // not the arithmetic around them -- are what an edge actually costs:
      // each pulls a 64-byte cache line to use 24 bytes of it.
      const Real dx[3] = {xi - fluid.positions[3 * j + 0],
                          yi - fluid.positions[3 * j + 1],
                          zi - fluid.positions[3 * j + 2]};
      const std::int64_t edge = row_begin + k;
      [&]<std::size_t... S>(std::index_sequence<S...>) {
        (std::get<S>(stages).edge(fluid, i, j, edge, dx,
                                  std::get<S>(accumulators)),
         ...);
      }(std::make_index_sequence<kStageCount>{});
    }

    // Fold order is the tuple order, which rule 2 above depends on.
    [&]<std::size_t... S>(std::index_sequence<S...>) {
      (std::get<S>(stages).finish(fluid, i, thread, std::get<S>(accumulators)),
       ...);
    }(std::make_index_sequence<kStageCount>{});
  });
}

} // namespace hagelslag
