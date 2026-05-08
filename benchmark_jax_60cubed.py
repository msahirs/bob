from __future__ import annotations

from time import perf_counter

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPH


def main() -> None:
    config = DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(1.4, 1.4, 1.4),
        fluid_min=(0.0, 0.0, 0.0),
        fluid_max=(1.22, 1.22, 1.22),
        fluid_counts=(60, 60, 60),
        particle_diameter=0.02,
        support_radius=0.04,
        boundary_method="bender2019",
        neighbor_search_backend="compactnsearch",
        boundary_map_resolution=(40, 40, 40),
        dt=0.0025,
        cfl_min_time_step_size=0.0025,
        cfl_max_time_step_size=0.0025,
        viscosity=0.001,
        boundary_viscosity=0.001,
        max_density_error_percent=0.05,
        max_divergence_error_percent=0.05,
        neighbor_max_particles_per_cell=16,
        neighbor_max_pairs_per_particle=24,
    )
    construct_t0 = perf_counter()
    solver = DFSPH(config)
    construct_s = perf_counter() - construct_t0

    steps = 5
    warmup_t0 = perf_counter()
    solver.run_compiled_steps(steps)
    warmup_s = perf_counter() - warmup_t0

    run_t0 = perf_counter()
    solver.run_compiled_steps(steps)
    elapsed_s = perf_counter() - run_t0
    print(
        f"particles={solver.positions.shape[0]} "
        f"construct_s={construct_s:.3f} "
        f"warmup_s={warmup_s:.3f} "
        f"steps={steps} "
        f"elapsed_s={elapsed_s:.3f} "
        f"step_s={elapsed_s / steps:.4f} "
        f"last_step_s={solver.last_step_stats['elapsed_s']:.4f} "
        f"overflow={solver.last_step_stats.get('neighbor_overflow_count', 0.0):.0f}"
    )


if __name__ == "__main__":
    main()
