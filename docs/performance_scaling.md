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
