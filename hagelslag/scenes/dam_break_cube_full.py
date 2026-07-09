"""Full-resolution dam break with a floating rigid cube, water-like settings.

A dam-break water column (100^3 = 1,000,000 fluid particles, fixed particle
count/domain, fluid-box geometry shaped as a proper collapsing column rather
than a full-domain fill) releases into an open region of the container where a
lighter-than-water cube is dropped. Every step's positions/velocities/densities
and the cube's rigid-body pose are saved to disk (streamed one frame at a time,
not buffered in memory) for later high-quality offline rendering.

Run:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_cube_full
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
    """Dam-break column + floating cube at approximately particle_count^3 fluid
    particles.

    Domain box is fixed; the fluid box is shaped as a dam-break column (not a
    full-domain fill) so the water actually collapses into open space where the
    cube sits. The column's three extents are unequal, so fluid_counts must be
    proportional to those extents (not all equal to particle_count) to get a
    uniform particle spacing on every axis -- using equal counts on an
    unequal-extent box gives a different spacing per axis, which starves the
    support radius of neighbors on the coarser axes. particle_count sets the
    total particle budget (particle_count^3), not a literal per-axis count.
    """
    domain_max = (1.1, 1.1, 1.1)
    # Dam-break column: lower-left region of the domain, leaving an open region
    # (x > 0.55) for the wave to flood into and for the cube to float in.
    fluid_min = (0.05, 0.05, 0.05)
    fluid_max = (0.55, 0.95, 1.05)
    extents = tuple(fluid_max[i] - fluid_min[i] for i in range(3))
    target_particles = particle_count**3
    volume = extents[0] * extents[1] * extents[2]
    spacing = (volume / target_particles) ** (1.0 / 3.0)
    fluid_counts = tuple(max(round(extents[i] / spacing), 1) for i in range(3))
    # Cube dropped above the resting water surface in the open region.
    cube_size = (0.15, 0.15, 0.15)
    cube_center = (0.82, 0.55, 0.55)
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
        rigid_cubes=(
            {"center": cube_center, "size": cube_size, "density": 500.0},
        ),
        output_dir=output_dir,
    )


def run(sim_time_s: float, dt: float, output_dir: str, log_every: int, particle_count: int) -> None:
    config = build_config(output_dir, dt, particle_count)
    steps = round(sim_time_s / dt)

    sim = Simulation(config)
    time_step = sim.time_step

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))

    cube_index = 1  # body 0 is the container, body 1 is the cube.
    n_particles = int(time_step.particle_capacity)
    print(
        f"particles={n_particles} steps={steps} dt={dt} sim_time={sim_time_s}s "
        f"output_dir={out}",
        flush=True,
    )

    cube_trajectory: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    sim_wall_t0 = time.perf_counter()
    sim_time = 0.0
    for step in range(1, steps + 1):
        state = sim.step()
        report = time_step.last_step_report
        dt_used = report.dt_used if report is not None else float(state.time)
        sim_time += dt_used

        cube_pos = np.asarray(time_step.rigid_body_positions[cube_index], dtype=np.float32)
        cube_rot = np.asarray(time_step._body_rotations[cube_index], dtype=np.float32)
        cube_trajectory.append((step, sim_time, cube_pos.copy(), cube_rot.copy()))

        np.savez_compressed(
            out / f"snapshot_{step:05d}.npz",
            positions=np.asarray(state.positions, dtype=np.float32),
            velocities=np.asarray(state.velocities, dtype=np.float32),
            densities=np.asarray(state.densities, dtype=np.float32),
            time=np.asarray(sim_time, dtype=np.float64),
            step=np.asarray(step, dtype=np.int32),
            cube_position=cube_pos,
            cube_rotation=cube_rot,
        )

        if log_every > 0 and (step % log_every == 0 or step == 1 or step == steps):
            elapsed = time.perf_counter() - sim_wall_t0
            max_v = float(report.max_velocity) if report is not None else 0.0
            eta_s = elapsed / step * (steps - step)
            print(
                f"step {step:5d}/{steps}  t={sim_time:6.3f}s  "
                f"cube=({cube_pos[0]:.3f},{cube_pos[1]:.3f},{cube_pos[2]:.3f})  "
                f"max_v={max_v:.3f}  wall={elapsed:7.1f}s  eta={eta_s/60:5.1f}min",
                flush=True,
            )

    np.savez_compressed(
        out / "cube_trajectory.npz",
        steps=np.asarray([s for s, _, _, _ in cube_trajectory], dtype=np.int32),
        times=np.asarray([t for _, t, _, _ in cube_trajectory], dtype=np.float64),
        positions=np.asarray([p for _, _, p, _ in cube_trajectory], dtype=np.float32),
        rotations=np.asarray([r for _, _, _, r in cube_trajectory], dtype=np.float32),
    )

    total_wall = time.perf_counter() - sim_wall_t0
    print(f"\n=== done: {steps} steps, {total_wall/60:.1f} min wall time ===", flush=True)
    print(f"wrote {steps} snapshots + cube_trajectory.npz + config.json to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-res dam break with a floating cube (all steps saved).")
    parser.add_argument("--sim-time", type=float, default=3.0, help="Simulated time in seconds.")
    parser.add_argument("--dt", type=float, default=0.001, help="Fixed timestep.")
    parser.add_argument("--particle-count", type=int, default=80, help="Particles per axis (particle_count^3 total).")
    parser.add_argument("--output-dir", type=str, default="outputs/dam_break_cube_full")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    run(args.sim_time, args.dt, args.output_dir, args.log_every, args.particle_count)


if __name__ == "__main__":
    main()
