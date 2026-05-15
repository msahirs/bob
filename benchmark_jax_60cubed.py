from __future__ import annotations

import os
import sys
from threading import Timer
from time import perf_counter

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPH


BENCHMARK_TIMEOUT_S = 30.0


def _timeout_exit() -> None:
    print(f"benchmark timed out after {BENCHMARK_TIMEOUT_S:.0f}s", file=sys.stderr, flush=True)
    os._exit(124)


def main() -> None:
    config = DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.4, 1.4, 1.4),
        fluid_min=(0.0, 0.0, 0.0),
        fluid_max=(1.22, 1.22, 1.22),
        fluid_counts=(60, 60, 60),
        boundary_method="bender2019",
        neighbor_search_backend="compactnsearch",
        boundary_map_resolution=(40, 40, 40),
        dt=0.0025,
        cfl_min_time_step_size=0.0025,
        cfl_max_time_step_size=0.0025,
        viscosity=0.001,
        boundary_viscosity=0.001,
        neighbor_max_particles_per_cell=16,
        neighbor_max_pairs_per_particle=24,
    )
    construct_t0 = perf_counter()
    solver = DFSPH(config)
    construct_s = perf_counter() - construct_t0

    steps = 5
    warmup_t0 = perf_counter()
    solver.run_steps(steps)
    warmup_s = perf_counter() - warmup_t0

    run_t0 = perf_counter()
    solver.run_steps(steps)
    elapsed_s = perf_counter() - run_t0
    print(
        f"particles={solver.positions.shape[0]} "
        f"construct_s={construct_s:.3f} "
        f"warmup_s={warmup_s:.3f} "
        f"steps={steps} "
        f"elapsed_s={elapsed_s:.3f} "
        f"step_s={elapsed_s / steps:.4f} "
        f"last_step_s={solver.last_step_stats['elapsed_s']:.4f} "
        f"pressure_iter={solver.last_step_stats['pressure_iterations']:.0f} "
        f"divergence_iter={solver.last_step_stats['divergence_iterations']:.0f} "
        f"pressure_pct={solver.last_step_stats['pressure_actual_percent']:.4f} "
        f"divergence_pct={solver.last_step_stats['divergence_actual_percent']:.4f} "
        f"overflow={solver.last_step_stats.get('neighbor_overflow_count', 0.0):.0f}"
    )


if __name__ == "__main__":
    timer = Timer(BENCHMARK_TIMEOUT_S, _timeout_exit)
    timer.daemon = True
    timer.start()
    try:
        main()
    finally:
        timer.cancel()
