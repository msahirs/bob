"""Full-resolution dam break, water-like settings, optional floating cube.

A dam-break water column releases into an open region of a closed container.
Domain box is fixed (2:1:1 x:y:z) so the wave has a long open run to flood
into; the fluid box is shaped as a dam-break column (not a full-domain fill)
so the water actually collapses. particle_count sets the total particle
budget (particle_count^3); since the column's extents are unequal,
fluid_counts is derived proportionally from a uniform spacing (not set equal
on all three axes). Every --save-every'th step's positions/velocities/
densities/pressure are saved to disk (streamed one frame at a time, not
buffered in memory; the final step is always saved) for later offline
rendering. Pass --with-cube to drop a lighter-than-water rigid cube into the
open region; its trajectory is tracked every step and saved alongside the
fluid snapshots regardless of --save-every.

Run:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_full
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_full --with-cube
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..boundaries.rigid_geometry import BoxGeometry, RigidBodyDefinition
from ..runtime.config import DamBreakConfig
from ..sim import Simulation

CUBE_SIZE = (0.15, 0.15, 0.15)
# Rests on the floor at 60% along x, centered in z; density < water (1000) so
# it floats once the wave reaches it.
CUBE_CENTER = (0.60 * 2.2, 0.5 * CUBE_SIZE[1], 0.5 * 1.1)
CUBE_DENSITY = 500.0


def build_config(output_dir: str, dt: float, particle_count: int, with_cube: bool) -> DamBreakConfig:
    """Dam-break column at approximately particle_count^3 fluid particles,
    with an optional floating rigid cube. Domain is a 2:1:1 (x:y:z) box so
    the wave has a long open run along x to flood into."""
    domain_max = (2.2, 1.1, 1.1)
    # Dam-break column: lower-left region of the domain, leaving an open region
    # (x > 0.55) for the wave to flood into (and for the cube to float in).
    fluid_min = (0.05, 0.05, 0.05)
    fluid_max = (0.55, 0.95, 1.05)
    extents = tuple(fluid_max[i] - fluid_min[i] for i in range(3))
    target_particles = particle_count**3
    volume = extents[0] * extents[1] * extents[2]
    spacing = (volume / target_particles) ** (1.0 / 3.0)
    fluid_counts = tuple(max(round(extents[i] / spacing), 1) for i in range(3))
    rigid_bodies = (
        (RigidBodyDefinition(BoxGeometry(CUBE_SIZE), CUBE_CENTER, CUBE_DENSITY),)
        if with_cube
        else ()
    )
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
        rigid_bodies=rigid_bodies,
        output_dir=output_dir,
    )


def run(
    steps: int,
    dt: float,
    output_dir: str,
    log_every: int,
    particle_count: int,
    with_cube: bool,
    save_every: int = 1,
) -> None:
    config = build_config(output_dir, dt, particle_count, with_cube)

    sim = Simulation(config)
    time_step = sim.time_step

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))

    cube_index = 1 if with_cube else None  # body 0 is the container, body 1 is the cube.
    n_particles = int(time_step.particle_capacity)
    print(
        f"particles={n_particles} steps={steps} dt={dt} sim_time={steps * dt:.3f}s "
        f"with_cube={with_cube} output_dir={out}",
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

        cube_pos = cube_rot = None
        if cube_index is not None:
            cube_pos = np.asarray(time_step.rigid_body_positions[cube_index], dtype=np.float32)
            cube_rot = np.asarray(time_step._body_rotations[cube_index], dtype=np.float32)
            cube_trajectory.append((step, sim_time, cube_pos.copy(), cube_rot.copy()))

        if save_every > 0 and (step % save_every == 0 or step == steps):
            snapshot_kwargs = dict(
                positions=np.asarray(state.positions, dtype=np.float32),
                velocities=np.asarray(state.velocities, dtype=np.float32),
                densities=np.asarray(state.densities, dtype=np.float32),
                pressure=np.asarray(state.pressure, dtype=np.float32),
                time=np.asarray(sim_time, dtype=np.float64),
                step=np.asarray(step, dtype=np.int32),
            )
            if cube_pos is not None:
                snapshot_kwargs["cube_position"] = cube_pos
                snapshot_kwargs["cube_rotation"] = cube_rot
            np.savez_compressed(out / f"snapshot_{step:05d}.npz", **snapshot_kwargs)

        if log_every > 0 and (step % log_every == 0 or step == 1 or step == steps):
            elapsed = time.perf_counter() - sim_wall_t0
            max_v = float(report.max_velocity) if report is not None else 0.0
            eta_s = elapsed / step * (steps - step)
            cube_info = (
                f"cube=({cube_pos[0]:.3f},{cube_pos[1]:.3f},{cube_pos[2]:.3f})  "
                if cube_pos is not None
                else ""
            )
            print(
                f"step {step:5d}/{steps}  t={sim_time:6.3f}s  {cube_info}"
                f"max_v={max_v:.3f}  wall={elapsed:7.1f}s  eta={eta_s/60:5.1f}min",
                flush=True,
            )

    if cube_trajectory:
        np.savez_compressed(
            out / "cube_trajectory.npz",
            steps=np.asarray([s for s, _, _, _ in cube_trajectory], dtype=np.int32),
            times=np.asarray([t for _, t, _, _ in cube_trajectory], dtype=np.float64),
            positions=np.asarray([p for _, _, p, _ in cube_trajectory], dtype=np.float32),
            rotations=np.asarray([r for _, _, _, r in cube_trajectory], dtype=np.float32),
        )

    total_wall = time.perf_counter() - sim_wall_t0
    n_snapshots = len(range(save_every, steps + 1, save_every)) if save_every > 0 else 0
    if save_every > 0 and steps % save_every != 0:
        n_snapshots += 1  # final step is always saved even if off-cadence
    print(f"\n=== done: {steps} steps, {total_wall/60:.1f} min wall time ===", flush=True)
    extra = " + cube_trajectory.npz" if cube_trajectory else ""
    print(f"wrote {n_snapshots} snapshots{extra} + config.json to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-res dam break, optional floating cube.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--particle-count", type=int, default=60, help="Particles per axis (particle_count^3 total).")
    parser.add_argument("--output-dir", type=str, default="outputs/dam_break_full")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1, help="Save a snapshot every N steps (final step always saved).")
    parser.add_argument("--with-cube", action="store_true", help="Drop a lighter-than-water rigid cube into the flood region.")
    args = parser.parse_args()
    run(args.steps, args.dt, args.output_dir, args.log_every, args.particle_count, args.with_cube, args.save_every)


if __name__ == "__main__":
    main()
