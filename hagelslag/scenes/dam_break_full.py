"""Full-resolution dam break (no rigid body), water-like settings.

A dam-break water column releases into an open region of a closed container.
Domain box is fixed; the fluid box is shaped as a dam-break column (not a
full-domain fill) so the water actually collapses. particle_count sets the
total particle budget (particle_count^3); since the column's extents are
unequal, fluid_counts is derived proportionally from a uniform spacing (not
set equal on all three axes), matching hagelslag.scenes.dam_break_cube_full's
geometry logic. Every step's positions/velocities/densities are saved to disk
(streamed one frame at a time, not buffered in memory) for later offline
rendering.

Run:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_full
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..runtime.config import DamBreakConfig
from ..sim import Simulation


def build_config(output_dir: str, dt: float, particle_count: int) -> DamBreakConfig:
    """Dam-break column at approximately particle_count^3 fluid particles, no
    rigid bodies."""
    domain_max = (1.1, 1.1, 1.1)
    # Dam-break column: lower-left region of the domain, leaving an open region
    # (x > 0.55) for the wave to flood into.
    fluid_min = (0.05, 0.05, 0.05)
    fluid_max = (0.55, 0.95, 1.05)
    extents = tuple(fluid_max[i] - fluid_min[i] for i in range(3))
    target_particles = particle_count**3
    volume = extents[0] * extents[1] * extents[2]
    spacing = (volume / target_particles) ** (1.0 / 3.0)
    fluid_counts = tuple(max(round(extents[i] / spacing), 1) for i in range(3))
    return DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=domain_max,
        fluid_min=fluid_min,
        fluid_max=fluid_max,
        fluid_counts=fluid_counts,
        boundary_method="bender2019",
        density0=1000.0,
        dt=dt,
        cfl_min_time_step_size=dt,
        cfl_max_time_step_size=dt,
        output_dir=output_dir,
    )


def run(steps: int, dt: float, output_dir: str, log_every: int, particle_count: int) -> None:
    config = build_config(output_dir, dt, particle_count)

    sim = Simulation(config)
    time_step = sim.time_step

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))

    n_particles = int(time_step.particle_capacity)
    print(
        f"particles={n_particles} steps={steps} dt={dt} sim_time={steps * dt:.3f}s "
        f"output_dir={out}",
        flush=True,
    )

    sim_wall_t0 = time.perf_counter()
    sim_time = 0.0
    for step in range(1, steps + 1):
        state = sim.step()
        report = time_step.last_step_report
        dt_used = report.dt_used if report is not None else float(state.time)
        sim_time += dt_used

        np.savez_compressed(
            out / f"snapshot_{step:05d}.npz",
            positions=np.asarray(state.positions, dtype=np.float32),
            velocities=np.asarray(state.velocities, dtype=np.float32),
            densities=np.asarray(state.densities, dtype=np.float32),
            time=np.asarray(sim_time, dtype=np.float64),
            step=np.asarray(step, dtype=np.int32),
        )

        if log_every > 0 and (step % log_every == 0 or step == 1 or step == steps):
            elapsed = time.perf_counter() - sim_wall_t0
            max_v = float(report.max_velocity) if report is not None else 0.0
            eta_s = elapsed / step * (steps - step)
            print(
                f"step {step:5d}/{steps}  t={sim_time:6.3f}s  max_v={max_v:.3f}  "
                f"wall={elapsed:7.1f}s  eta={eta_s/60:5.1f}min",
                flush=True,
            )

    total_wall = time.perf_counter() - sim_wall_t0
    print(f"\n=== done: {steps} steps, {total_wall/60:.1f} min wall time ===", flush=True)
    print(f"wrote {steps} snapshots + config.json to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-res dam break, no rigid body (all steps saved).")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--particle-count", type=int, default=60, help="Particles per axis (particle_count^3 total).")
    parser.add_argument("--output-dir", type=str, default="outputs/dam_break_full")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    run(args.steps, args.dt, args.output_dir, args.log_every, args.particle_count)


if __name__ == "__main__":
    main()
