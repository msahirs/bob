# Parallel scaling on the dam break: what is achievable and why

Measured 2026-09-22 on the 8-physical-core Ryzen 9 5900HS (16 logical CPUs;
`nproc` reports 16, that is not a core count). f64, dam break, 125k particles
(`--particle-count 50`), median ms/step over 35 steps with 5 warmup dropped.

## Result

TreeNSearch replaced CompactNSearch as the neighbourhood search backend.
The search phase got **2.6x faster single-threaded** and now scales 3.8x;
total single-thread step time fell from 380 ms to 302 ms.

Overall scaling on 8 threads is **2.78x (35% efficiency)**, not the 85%
(6.8x) that was asked for. The gap is not a code-quality problem and is not
reachable by better load balancing. It is a hardware bandwidth limit, measured
below.

| phase  |  t=1   |  t=2   |  t=4   |  t=8   | S(8) |
|--------|--------|--------|--------|--------|------|
| search |  41.58 |  24.72 |  16.79 |  10.90 | 3.81 |
| bndry  |  12.23 |   7.96 |   7.54 |   4.09 | 2.99 |
| dens   |  53.85 |  36.13 |  32.40 |  23.64 | 2.28 |
| div    |  35.81 |  29.98 |  25.33 |  14.76 | 2.43 |
| npf    | 110.92 |  70.66 |  51.90 |  36.62 | 3.03 |
| press  |  46.66 |  32.23 |  28.89 |  18.09 | 2.58 |
| TOTAL  | 301.67 | 202.25 | 163.30 | 108.48 | 2.78 |

Against the previous CompactNSearch numbers at the same size, total went
380 -> 302 ms at t=1 and 146 -> 108 ms at t=8.

## Why 85% is not reachable on this machine

The machine's DRAM bandwidth saturates at four threads. A plain streaming
dot product over a working set larger than L3 measures:

| working set | t=1 | t=2 | t=4 | t=8 |
|-------------|-----|-----|-----|-----|
| 4 MB (L2/L3 resident)  | 1.00x | 1.99x | 3.94x | **7.66x** |
| 16 MB (L3 resident)    | 1.00x | 2.00x | 3.99x | **7.93x** |
| 64 MB (DRAM)           | 1.00x | 1.89x | 2.30x | **1.75x** |
| 512 MB (DRAM)          | 1.00x | 1.92x | 2.51x | **2.28x** |

Cache-resident work scales at 96-99% efficiency on all 8 cores. DRAM-resident
work peaks near 29 GB/s at 4 threads and then gets *worse* -- 8 threads is
slower than 4. So the 85% target is achievable only for data that fits in
cache, and is arithmetically impossible for data that does not.

At 125k particles the solver streams ~52 MB of edge payload per sweep
(4.4M edges x 12 B of gradient + index). That is squarely in the DRAM regime.

## It is bandwidth, not imbalance

Same kernel shape, same FLOP count, three variants:

| variant | t=1 | t=2 | t=4 | t=8 |
|---------|-----|-----|-----|-----|
| real gather, static schedule      | 1.00x | 1.87x | 2.48x | **2.02x** |
| real gather, `dynamic,256`        | 1.00x | 1.84x | 2.49x | **2.13x** |
| identical FLOPs, cache-resident   | 1.00x | 2.03x | 3.48x | **4.58x** |

Removing load imbalance entirely (fine-grained dynamic scheduling) buys
0.11x. Making the same arithmetic cache-resident buys 2.5x. The limiter is
where the bytes come from, not how the work is divided -- which is why
TreeNSearch's better octree-leaf balancing helps the *search* phase (3.81x,
it has reuse) and cannot help the solver sweeps (~2.3x, single-pass streams).

Spatial blocking was tested and does not help either: blocking accelerates
data that is *revisited*, and the kernel gradients and neighbour indices are
read exactly once per sweep.

## What would actually reach 85%

Reduce bytes per edge so the working set lands in cache, or stop materialising
edges at all:

1. **Drop the gradient cache, recompute grad W in the sweep.** Trades a
   square root and a polynomial per edge for 12 B/edge of traffic. On a
   machine this bandwidth-starved and this FLOP-rich, that is likely a win on
   both time *and* scaling. Biggest single lever.
2. **f32 edge payload** (indices + gradient scale), accumulating in f64.
   Measured 25% faster in isolation; shrinks the stream by a third. Does not
   by itself leave the DRAM regime at this particle count.
3. **Fuse the sweeps.** `dens`, `div` and `press` each re-stream the same
   edge data. Fusing the Jacobi iterations that share a traversal amortises
   one stream over more arithmetic.
4. **Smaller problems genuinely do hit the target**: at ~20k particles the
   same kernel scales 5.5x, and cache-resident work reaches 7.9x. The 85%
   figure is a function of particles-per-core, not of the code.

Note (1) and (3) change the arithmetic ordering, so they need checking
against the physics baseline, not just timing.

## Reproducing

```
for t in 1 2 4 8; do
  OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
  python -m hagelslag.scenes.dam_break_full --particle-count 50 --steps 40 \
      --save-every 0 --timing --log-every 40 --output-dir outputs/scal/tree_t$t
done
```

`HAGELSLAG_SEARCH_BACKEND=compact` selects the old CompactNSearch backend for
an A/B; the default is TreeNSearch.

## Follow-up (2026-09-22): where the remaining time actually goes

The search win above did not move the total enough, so the solver sweeps were
profiled directly. Summary: **the solver is already running at ~85% of this
machine's peak DRAM bandwidth.** It is not inefficient; it is saturated.

### At the pinned 400k baseline

Against the CompactNSearch numbers recorded on 2026-09-04, same scene, f64:

| phase  | old t=1 | new t=1 | old t=8 | new t=8 |
|--------|---------|---------|---------|---------|
| search |  389.2  | **127.8** |  116.2  | **37.7** |
| dens   |  179.4  |   181.2 |   69.3  |  78.6 |
| div    |  121.3  |   105.9 |   63.7  |  51.5 |
| npf    |  980.2  |  **77.9** |  279.0  | **33.2** |
| press  |  178.0  |   157.8 |   93.3  |  70.3 |
| TOTAL  | 1903.4  | **690.3** |  639.5  | **286.9** |

Total step time is **2.76x faster at t=1 and 2.23x faster at t=8**. Scaling is
2.41x (30%), because the phases that remain are the memory-bound ones.

### The achieved-bandwidth calculation

At 125k particles the step performs ~17 full edge traversals (dens 1, factor 1,
divergence 2 iterations x 2 passes, the Weiler CG ~6, pressure 2 iterations x 2
passes + finish). One traversal is 4.4M edges. Counting 4 B of index, 8 B of
gradient scale and the gathered neighbour position:

```
traffic/step  ~ 2.7 GB
at t=8 (108 ms)  ->  24.7 GB/s      measured DRAM roof ~29 GB/s
```

**~85% of peak.** There is no factor-of-two left in this design; the remaining
headroom to the roof is ~15%.

### What was ruled out, with measurements

Each of these was a plausible cause and each was tested and eliminated:

- **Load imbalance** -- replacing the static split with `dynamic,256` in an
  isolated replica of the sweep moves 8-thread scaling 2.02x -> 2.13x. Worth
  0.1x. Not the limiter.
- **Fork/join overhead** -- the Weiler CG opens ~32 parallel regions per step.
  One parallel-for over 125k particles costs 0.03 ms at t=8, so all 32 cost
  ~1 ms of a 108 ms step.
- **Thread affinity** -- verified with `sched_getcpu()`: at t=8 threads land on
  CPUs 0,2,4,6,8,10,12,14, i.e. eight distinct physical cores, no hyperthread
  sharing.
- **Stale z-order (gather locality)** -- sorting *more* often is slower, not
  faster: at t=8, `--z-sort 500` gives 105.0 ms, `20` gives 110.6 ms and `5`
  gives 116.6 ms. The displacement criterion already keeps the order fresh;
  extra sorts are pure cost.
- **Clock throttling** -- a pure-register workload with no memory traffic keeps
  90% of its single-thread per-thread throughput at t=8. Real, but it caps
  efficiency near 90%, not near 40%.

What *is* the limiter, isolated by ablation on a replica of the projection
sweep at t=8:

| variant | t=8 scaling |
|---|---|
| full sweep | 1.79x |
| same, but neighbour positions read from a small window (no scatter) | **3.72x** |
| same, but the gradient scale not streamed | 5.53x |

The **scattered neighbour-position gather** is the dominant term: ~105 MB of
cache-line traffic per traversal against 35 MB for the scale and 18 MB for the
indices. Every neighbour touched pulls a 64 B line to use 24 B of it, and in
3-D a particle's ~35 neighbours are spread over many lines however the array is
ordered. That is intrinsic to SPH on this memory system.

### f32 edge scale: tested, measured, reverted

Storing the per-edge gradient scale as float (accumulating in Real) halves that
stream. It was implemented and measured:

- **Speed: 108.5 -> 105.5 ms at t=8, i.e. 2.8%.** Far less than the traffic
  arithmetic suggests, because the scale is the *sequential* stream -- the
  hardware prefetcher already handles it well -- while the scattered gather is
  untouched.
- **Cost: it breaks the differentiability contract.**
  `test_bender_step_pullback_matches_finite_difference` fails, with the Enzyme
  pullback and a central difference at eps=1e-6 disagreeing at 4e-5 relative
  against a 2e-7 tolerance. f32 storage quantises the step function at exactly
  the scale the finite-difference probe samples.

2.8% is not worth breaking the gradients, so this was reverted. Worth knowing
that the option exists and what it costs, if a non-differentiable fast path is
ever wanted.

### What would actually help

Everything cheap has been taken. What remains is structural:

1. **Reduce traversals per step** (17 today). Fusing the two passes inside one
   Jacobi iteration is *not* valid -- pass 2 reads `pressure_acceleration[j]`
   for neighbours j that pass 1 writes, which is what the barrier between them
   enforces. Fusing across *phases* that do not share that dependency (the
   factor pass into the density pass) is valid and is the honest remaining win.
2. **Mixed precision for the whole particle array**, not just the edge scale.
   f32 positions/velocities halve the gather traffic, which is the term that
   actually dominates. Same differentiability objection applies.
3. **Accept the roof.** At 24.7 of 29 GB/s, the productive question is no
   longer "why is scaling poor" but "how few bytes can a step touch".

The 85%-efficiency target is not reachable for this solver on this machine at
production particle counts. It is reachable per-phase only for `search` (3.81x,
because an octree search has reuse) and for problems small enough to stay
resident in the 16 MB L3 -- which at f64 with ~35 neighbours means roughly
20-30k particles, not 400k.

## Update: density+factor fusion (2026-09-22)

The first of the structural levers above is done. The DFSPH factor now runs as
a trailing stage inside the density traversal instead of a pass of its own,
removing one full walk of the neighbour rows per step (17 -> 16).

| size | t=8 before | t=8 after | gain |
|---|---|---|---|
| 125k | 110.6 ms | **101.2 ms** | 8.5% |
| 400k | 286.9 ms | **265.9 ms** | 7.3% |
| 64k, RKPM on | 45.4 ms | **42.2 ms** | 7.2% |

The interesting number is that `dens` barely moves at 125k -- 23.5 -> 22.9 ms
-- while absorbing the entire factor pass. A bandwidth-bound stage that is
already waiting on memory can take on another stage's arithmetic almost for
free, which is the whole argument for fusion over micro-optimisation here.

Physics is bit-identical, not approximately equal: after 30 steps at 8 threads
the fused and unfused builds agree with a position Chamfer distance of exactly
0 over a 64000/64000 bijection, and max|diff| of exactly 0 on velocities,
densities and pressure. The gradient-correction path is bit-identical too.

Fusion applies on the RKPM gradient-correction path too, at 45.44 -> 42.18 ms
(7.2%) for 64k particles at t=8, also bit-identical. It was briefly gated off
there on the grounds that the correction sits between density and factor and
reads `fluid.densities[j]`. That was the wrong test: the correction is neither
upstream nor downstream of the factor -- the factor reads only the
*uncorrected* boundary gradient cache -- so the factor moves ahead of it and
the correction follows unchanged. Apply the dependency rules to the stages
being fused, not to whatever sits between them. See `docs/architecture.md`.

Remaining from the list above: fusing further stage pairs that pass the same
test, and whole-array mixed precision (which attacks the scattered gather, the
term that actually dominates, but carries the same differentiability objection
that sank the f32 edge scale).
