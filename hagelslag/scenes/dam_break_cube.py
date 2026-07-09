"""Dam break with a floating rigid cube.

Reproduces the SPlisHSPlasH Bender2019 fluid<->rigid coupling: a pool of fluid
is released in a closed container, and a lighter-than-water cube (a dynamic
Bender boundary body with ``solid_inside=True``) is dropped just above the
surface. Fluid pressure forces accumulated during the DFSPH pressure/divergence
solves drive the cube, which then integrates under those forces plus gravity and
a signed-distance-field container backstop.

Run:
    JAX_PLATFORMS=cpu python -m hagelslag.scenes.dam_break_cube --steps 400
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..runtime.config import DamBreakConfig
from ..sim import Simulation


def build_config(output_dir: str = "outputs/dam_break_cube") -> DamBreakConfig:
    """A modest closed-container dam break with a single floating cube.

    Uses the source-like particle sizing that the smoke test exercises so the
    fluid solve is well behaved, and places a half-submerged low-density cube.
    """
    diameter = 0.025
    support = 2.0 * diameter
    # Gravity is along -y, so y is "up". Fluid pool fills the lower part of the
    # container in y; the cube starts above the pool surface in y.
    fluid_min = (diameter, diameter, diameter)
    fluid_max = (0.40, 0.20, 0.40)
    # A cube lighter than water so it floats; dropped just above the pool.
    cube_size = (0.08, 0.08, 0.08)
    cube_center = (0.30, 0.34, 0.30)
    return DamBreakConfig(
        domain_min=(0.0, 0.0, 0.0),
        domain_max=(0.60, 0.60, 0.60),
        fluid_min=fluid_min,
        fluid_max=fluid_max,
        particle_diameter=diameter,
        support_radius=support,
        boundary_method="bender2019",
        density0=1000.0,
        dt=0.001,
        # Water-like standard viscosity (inherits config defaults: viscosity 0.01,
        # boundary_viscosity 0.0), matching SPlisHSPlasH's DamBreakWithObjects.
        cfl_min_time_step_size=0.0002,
        cfl_max_time_step_size=0.002,
        rigid_cubes=(
            {"center": cube_center, "size": cube_size, "density": 500.0},
        ),
        output_dir=output_dir,
    )


def run(steps: int, log_every: int, save_every: int, output_dir: str) -> None:
    config = build_config(output_dir)
    sim = Simulation(config)
    time_step = sim.time_step

    cube_index = 1  # body 0 is the container, body 1 is the cube.
    trajectory: list[tuple[int, float, np.ndarray, float]] = []
    sim_time = 0.0
    for step in range(1, steps + 1):
        state = sim.step()
        report = time_step.last_step_report
        sim_time += report.dt_used if report is not None else float(state.time)
        cube_pos = np.asarray(time_step.rigid_body_positions[cube_index])
        max_vel = float(report.max_velocity) if report is not None else 0.0
        if log_every > 0 and (step % log_every == 0 or step == 1):
            print(
                f"step {step:4d}  t={sim_time:6.3f}s  cube=({cube_pos[0]:.3f}, "
                f"{cube_pos[1]:.3f}, {cube_pos[2]:.3f})  max_fluid_v={max_vel:.3f}",
                flush=True,
            )
        if save_every and (step % save_every == 0):
            trajectory.append((step, sim_time, cube_pos.copy(), max_vel))

    heights = np.asarray([p[2] for _, _, p, _ in trajectory]) if trajectory else np.asarray([])
    final_pos = np.asarray(time_step.rigid_body_positions[cube_index])
    print("\n=== summary ===")
    print(f"final cube position: {final_pos}")
    if heights.size:
        print(f"cube height z: start~{trajectory[0][2][2]:.3f}  min={heights.min():.3f}  "
              f"max={heights.max():.3f}  final={final_pos[2]:.3f}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if trajectory:
        np.savez_compressed(
            out / "cube_trajectory.npz",
            steps=np.asarray([s for s, _, _, _ in trajectory]),
            times=np.asarray([t for _, t, _, _ in trajectory]),
            positions=np.asarray([p for _, _, p, _ in trajectory]),
            max_velocity=np.asarray([v for _, _, _, v in trajectory]),
        )
    sim.write_output_bundle()
    print(f"wrote outputs to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dam break with a floating rigid cube.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="outputs/dam_break_cube")
    args = parser.parse_args()
    run(args.steps, args.log_every, args.save_every, args.output_dir)


if __name__ == "__main__":
    main()
