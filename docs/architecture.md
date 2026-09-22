# Adding models, solvers and stages

This is a map of the extension points, written for someone adding a new
viscosity model, boundary model, pressure solver or gather stage. It describes
the seams that exist, not an aspiration.

## The shape of a stage

Every SPH stage is written **once**, against a *loop policy*, and instantiated
twice:

```cpp
template <class Loop>
void applyWith(const FluidModelView &fluid, /* ... */, Loop loop) {
  loop.particles(count, [&](std::int64_t i, int thread) { /* ... */ });
}
```

- `ParallelParticleLoop` for the forward solve.
- `DifferentiableParticleLoop` for the replay, which must be serial so Enzyme
  sees one trace and the summation order is reproducible.

Both live in [`solvers/sph/_particle_loop.h`](../hagelslag/solvers/sph/_particle_loop.h).
Do not declare a private copy; that is what the cleanup removed.

Pick the call shape by what the stage does:

| call | balancing | use for |
|---|---|---|
| `gather(fluid, fn)` | by CSR edge count | anything walking neighbour lists |
| `uniform(count, fn)` | flat static split | per-particle work, no neighbours |
| `particles(count, fn)` | static, chunked | per-particle work dominated by boundary samples |

Callbacks are always `fn(particle, thread)`. Ignore `thread` if unused.

## Adding a viscosity model

1. Write `_viscosity_<name>.{h,cpp}` with an `applyWith<Loop>` and the two
   thin wrappers that instantiate it (see `_viscosity_takahashi2015.cpp`, the
   smallest example).
2. Add the enum value in `solvers/sph/_types.h`.
3. Add the two `case` arms in `forces/viscosity/_viscosity_state.cpp` --
   allocation and dispatch. This is the **only** file that switches on the
   enum; the time step never learns the model exists.
4. Add the source to `HAGELSLAG_NATIVE_CORE_SOURCES` in `CMakeLists.txt`.

Per-model state is hidden behind `ViscosityState`'s pimpl, so nothing above it
needs a new header.

## Adding a boundary model

Boundary representation is already polymorphic behind the helpers in
[`solvers/sph/_neighbor_iteration.h`](../hagelslag/solvers/sph/_neighbor_iteration.h)
-- `forEachBoundaryNeighbor`, `boundaryNeighborCount`, `boundaryVolumeGradient`.
A kernel written against those works for particle-sample walls and volume maps
alike, because the two differ only in how a contact is addressed
(`[body, particle]` vs a neighbour-list edge). Use them rather than indexing
boundary buffers directly, and a new representation stays a change to those
helpers instead of a change to every kernel.

## Fusing stages that share a traversal

Once a stage is bandwidth-bound -- and at production particle counts they all
are, the solver runs at ~85% of peak DRAM bandwidth -- the only way to make it
faster is to touch fewer bytes. Two stages walking the *same* neighbour rows
can share one traversal.

The seam is [`solvers/sph/_fused_gather.h`](../hagelslag/solvers/sph/_fused_gather.h).
A stage exposes `begin`/`edge`/`finish`, and `fusedGather` runs any number of
them over a single walk. Simpler cases use a *trailing stage*: a callable run
at the end of each particle's work, which is how the DFSPH factor joins the
density pass.

**Fusion is opt-in and never removes the unfused path.** The density kernel's
`TrailingStage` defaults to a no-op, so an unfused pass compiles to exactly
what it did before, and `computeDFSPHFactor` is still callable standalone. The
shared arithmetic lives in one function (`computeDFSPHFactorForParticle`) that
both paths call, so they cannot drift apart. No combination is hardcoded.

### The two rules

Fusion is legal only when:

1. **No stage reads a neighbour-indexed value another writes.** If stage B
   reads `x[j]` for neighbours `j` and stage A writes `x[i]`, they must stay in
   separate passes with a barrier between them. This is why the two passes
   inside a DFSPH Jacobi iteration cannot be fused -- the second reads
   `pressure_acceleration[j]` that the first writes.

   Apply this to the two stages you are actually fusing, not to whatever
   happens to sit between them in program order. The RKPM gradient correction
   does read `fluid.densities[j]`, and it does sit between density and factor
   -- but it is not downstream of the factor and the factor is not downstream
   of it (the factor reads only the *uncorrected* boundary gradient cache and
   its own row). So density+factor fusion is legal with the correction on, and
   the correction simply runs after the fused pass. An earlier version of this
   code gated the fusion off there and cost the RKPM path 7% for nothing.

2. **Same-particle reads are fine, in tuple order.** Stages run in order within
   each particle, so a later stage may read what an earlier one wrote for that
   same `i`. The factor reads the boundary gradient slots density just wrote
   for `i`, which is legal and order-dependent.

Rule 1 is a correctness requirement, not a tuning knob. State which rule a new
fusion relies on at the call site.

## Verifying a change

Three things, in order:

1. `./build/<dir>/hagelslag_native_tests` and `pytest tests/` -- 13 tests,
   including `test_bender_step_pullback_matches_finite_difference`, which
   compares Enzyme's pullback against a central difference at eps=1e-6. Any
   change to numeric *storage* can break this even when the forward physics is
   fine; an f32 edge-scale experiment did exactly that (see
   `performance_scaling.md`).
2. **Compare snapshots permutation-invariantly** (nearest neighbour / Chamfer).
   The z-sort reorders the particle array, so an index-wise diff of two runs
   reports ~0.7 m of nonsense for clouds that agree exactly.
3. Only then time it, with `--timing`, against the per-phase table.
