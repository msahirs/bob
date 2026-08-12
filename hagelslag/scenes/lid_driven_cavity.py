"""2-D lid-driven cavity benchmark at Re = 1000.

The Python scene composes two native Akinci boundary bodies: one stationary
body carrying the left, right and bottom walls, and a lid with prescribed unit
x velocity. Sampling, boundary volumes, neighbourhood search and all solver
work remain native C++.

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
from ._rest_state import rest_state_volume_factor

PARTICLES_PER_AXIS = 122
LID_SPEED = 1.0
# Sample sheets per wall. One sheet leaves Akinci's V = 1/sum_b W standing in
# for the entire solid, which over-weights it and leaves the first fluid layer
# permanently ~7.5% over-dense -- an error no particle arrangement can remove,
# so the pressure solve never meets its target. A second sheet enters that sum
# and roughly halves the artefact.
WALL_LAYERS = 2


def build_configuration(output_dir: str = "outputs/lid_driven_cavity") -> DamBreakConfig:
    """Return the 14,884-particle Re=1000 benchmark configuration.

    Cavity length and lid speed are both one, so Re = UL/nu fixes nu = 1e-3.
    The step size is CFL-limited by the lid rather than by the fluid, which
    starts at rest: 0.4*d/U.
    """
    particle_diameter = 1.0 / (PARTICLES_PER_AXIS + 1)
    cfl_time_step = 0.4 * particle_diameter / LID_SPEED
    return DamBreakConfig(
        domain_min=(0.0, 0.0, -0.5 * particle_diameter),
        domain_max=(1.0, 1.0, 0.5 * particle_diameter),
        fluid_min=(0.0, 0.0, -0.5 * particle_diameter),
        fluid_max=(1.0, 1.0, 0.5 * particle_diameter),
        fluid_counts=(PARTICLES_PER_AXIS, PARTICLES_PER_AXIS, 1),
        particle_diameter=particle_diameter,
        # The cavity is closed and gravity-free, so it cannot compact itself to
        # rest density the way a free-surface scene does. SPlisHSPlasH's 0.8
        # would leave every particle at 0.8*rho0, where DFSPH's one-sided
        # density constraint produces no pressure at all and the fluid opens
        # voids. Solve for the mass that makes the sampling a rest state.
        fluid_volume_factor=rest_state_volume_factor(
            PARTICLES_PER_AXIS, WALL_LAYERS
        ),
        boundary_method="akinci2012",
        sim2d=True,
        density0=1000.0,
        gravity=(0.0, 0.0, 0.0),
        dt=cfl_time_step,
        cfl_factor=1.0,
        cfl_min_time_step_size=1.0e-5,
        cfl_max_time_step_size=cfl_time_step,
        viscosity_method="standard",
        # Viscosity_Standard's d*nu*(m_j/rho_j)*... discretisation carries
        # d = 2*(dim+2), so its coefficient is the kinematic viscosity itself.
        # Re = U*L/nu = 1000.
        viscosity=1.0e-3,
        boundary_viscosity=1.0e-3,
        # A vorticity-refinement model injects energy the viscous term is
        # supposed to remove; the whole point of this benchmark is that the
        # viscosity alone sets Re.
        vorticity_method="none",
        # SPlisHSPlasH uses its analytic CubicKernel2D for true 2-D scenes;
        # its precomputed cubic table is the three-dimensional kernel.
        kernel_method="cubic",
        output_dir=output_dir,
    )


def create_simulation(
    output_dir: str = "outputs/lid_driven_cavity", *, precision: str = "f32"
) -> DFSPH:
    def build_boundary_bodies(native, scene):
        def box_surface(closed_faces):
            return native.create_akinci_box_boundary_surface(
                scene.domain_minimum,
                scene.domain_maximum,
                scene.boundary_particle_spacing,
                scene.boundary_map_parameters,
                closed_faces,
                WALL_LAYERS,
            )

        # One body per face would emit each corner twice -- and at the two top
        # corners the copies would disagree, one held at rest and one dragged
        # at the lid speed. Give the stationary body all three of its faces so
        # its sampler removes the shared corners, then drop the lid's end
        # points so the corners stay at rest (the non-leaky lid convention).
        walls = box_surface([1, 1, 1, 0, 0, 0])
        lid = box_surface([0, 0, 0, 1, 0, 0])

        samples = np.asarray(lid.akinci_boundary_particles, dtype=float).reshape(-1, 3)
        world_x = samples[:, 0] + lid.position[0]
        margin = 0.5 * scene.boundary_particle_spacing
        interior = (world_x > scene.domain_minimum[0] + margin) & (
            world_x < scene.domain_maximum[0] - margin
        )
        lid.akinci_boundary_particles = samples[interior].reshape(-1).tolist()
        lid.velocity = (LID_SPEED, 0.0, 0.0)
        return [walls, lid]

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
            f"particles={len(simulation.positions)} Re=1000 "
            f"dt_initial={simulation.dt:.8f} "
            f"dt_max={configuration.cfl_max_time_step_size:.8f} "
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
