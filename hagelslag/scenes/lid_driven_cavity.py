"""2-D lid-driven cavity benchmark at Re = 10,000.

The Python scene composes four native Akinci boundary bodies. Three are
stationary and the fourth has prescribed unit x velocity. Sampling, boundary
volumes, neighbourhood search and all solver work remain native C++.

Run the smoke case:

    OMP_NUM_THREADS=8 python -m hagelslag.scenes.lid_driven_cavity --steps 50
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import DamBreakConfig
from ..simulation import DFSPH


def build_configuration(output_dir: str = "outputs/lid_driven_cavity") -> DamBreakConfig:
    """Return the 40,000-particle Re=10,000 benchmark configuration.

    With cavity length and lid speed both one, Re = UL/nu gives
    ``nu = 1e-4``. The 2 ms value is the initial and maximum step; adaptive
    CFL control may select a smaller stable step.
    """
    particles_per_axis = 122
    particle_diameter = 1.0 / (particles_per_axis + 1)
    return DamBreakConfig(
        domain_min=(0.0, 0.0, -0.5 * particle_diameter),
        domain_max=(1.0, 1.0, 0.5 * particle_diameter),
        fluid_min=(0.0, 0.0, -0.5 * particle_diameter),
        fluid_max=(1.0, 1.0, 0.5 * particle_diameter),
        fluid_counts=(particles_per_axis, particles_per_axis, 1),
        particle_diameter=particle_diameter,
        boundary_method="akinci2012",
        sim2d=True,
        density0=1000.0,
        gravity=(0.0, 0.0, 0.0),
        dt=0.01,
        cfl_factor=1.0,
        cfl_min_time_step_size=1.0e-5,
        cfl_max_time_step_size=0.01,
        viscosity_method="weiler2018",
        viscosity=1.0e-4,
        boundary_viscosity=1.0e-4,
        vorticity_method="liu2021",
        vorticity_refinement_coefficient=1.0,
        vorticity_kinematic_viscosity=0.05,
        # SPlisHSPlasH uses its analytic CubicKernel2D for true 2-D scenes;
        # its precomputed cubic table is the three-dimensional kernel.
        kernel_method="cubic",
        output_dir=output_dir,
    )


def create_simulation(
    output_dir: str = "outputs/lid_driven_cavity", *, precision: str = "f32"
) -> DFSPH:
    def build_boundary_bodies(native, scene):
        wall_bodies = []
        for face in range(4):
            closed_faces = [0, 0, 0, 0, 0, 0]
            closed_faces[face] = 1
            wall_bodies.append(
                native.create_akinci_box_boundary_surface(
                    scene.domain_minimum,
                    scene.domain_maximum,
                    scene.boundary_particle_spacing,
                    scene.boundary_map_parameters,
                    closed_faces,
                )
            )
        wall_bodies[3].velocity = (1.0, 0.0, 0.0)
        return wall_bodies

    return DFSPH.create_with_boundary_bodies(
        build_configuration(output_dir),
        build_boundary_bodies,
        precision=precision,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--end-time", type=float, default=100.0)
    parser.add_argument("--output-dir", default="outputs/lid_driven_cavity")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=5)
    arguments = parser.parse_args()

    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = build_configuration(arguments.output_dir)
    (output_directory / "config.json").write_text(
        json.dumps(asdict(configuration), indent=2)
    )

    def save_snapshot(state) -> None:
        np.savez_compressed(
            output_directory / f"snapshot_{state.step:05d}.npz",
            positions=np.asarray(state.positions),
            velocities=np.asarray(state.velocities),
            densities=np.asarray(state.densities),
            pressure=np.asarray(state.pressure),
            time=np.asarray(state.time, dtype=np.float64),
            step=np.asarray(state.step, dtype=np.int32),
        )

    with create_simulation(
        arguments.output_dir, precision=arguments.precision
    ) as simulation:
        print(
            f"particles={len(simulation.positions)} Re=10000 "
            f"dt_initial={simulation.dt:.8f} dt_max=0.01000000 "
            f"precision={arguments.precision}",
            flush=True,
        )
        while (
            (arguments.steps is None or simulation.step_index < arguments.steps)
            and simulation._time < arguments.end_time
        ):
            remaining_time = arguments.end_time - simulation._time
            final_time_step = remaining_time <= simulation.dt
            if final_time_step:
                simulation.dt = remaining_time
            next_step = simulation.step_index + 1
            save_this_step = (
                arguments.save_every > 0
                and (next_step % arguments.save_every == 0 or final_time_step)
            )
            simulation.run(
                1,
                save_every=1 if save_this_step else 0,
                snapshot_callback=save_snapshot,
            )
            if arguments.log_every > 0 and (
                next_step == 1
                or next_step % arguments.log_every == 0
                or final_time_step
            ):
                report = simulation.last_step_report
                print(
                    f"step={next_step} time={simulation._time:.6f} "
                    f"dt={report.dt_used:.8f} "
                    f"dt_next={simulation.dt:.8f} "
                    f"vmax={report.max_velocity:.6f} "
                    f"p_iter={report.pressure.iterations} "
                    f"p_pct={report.pressure_actual_percent:.6f}% "
                    f"d_iter={report.divergence.iterations} "
                    f"d_pct={report.divergence_actual_percent:.6f}%",
                    flush=True,
                )
        print(
            f"steps={simulation.step_index} particles={len(simulation.positions)} "
            f"time={simulation._time:.9f} "
            f"dt_next={simulation.dt:.8f} "
            f"max_velocity={simulation.last_step_stats['max_velocity']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
