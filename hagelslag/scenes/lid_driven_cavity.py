"""2-D lid-driven cavity benchmark at Re = 1000.

The Python scene composes two native boundary bodies: one stationary body
carrying the left, right and bottom walls, and a lid with prescribed unit x
velocity. Sampling, boundary volumes, neighbourhood search and all solver work
remain native C++.

The defaults contain no model beyond the Navier-Stokes equations: the
divergence_free scheme, exactly integrated walls and Morris viscosity.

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
from ._rest_density import calibrate_rest_density

PARTICLES_PER_AXIS = 122
LID_SPEED = 1.0
# Two sheets at the fluid spacing. SPlisHSPlasH surface-samples the container
# mesh once, at 1.75*particleRadius in 2-D, which is enough for a wall the
# fluid only ever splashes against. A cavity packs fluid right up to the wall,
# so the near-wall kernel support has to be filled out to h = 2d or the density
# estimate is truncated there; measured, one 0.875d sheet costs 36 pressure
# iterations per step against 11 for two sheets at d.
WALL_LAYERS = 2
BOUNDARY_SPACING_FACTOR = 1.0


def particle_spacing(particles_per_axis: int, boundary_method: str) -> float:
    """Spacing at which the fluid lattice exactly fills the unit cavity."""
    if boundary_method == "bender2019":
        return 1.0 / particles_per_axis
    return 1.0 / (particles_per_axis + 1)


def build_configuration(
    output_dir: str = "outputs/lid_driven_cavity",
    *,
    particles_per_axis: int = PARTICLES_PER_AXIS,
    vorticity_method: str = "none",
    vorticity_kinematic_viscosity: float = 0.05,
    viscosity_method: str = "morris1997",
    viscosity: float = 1.0e-3,
    kernel_method: str = "cubic",
    boundary_method: str = "bender2019",
    gradient_correction: bool = False,
    scheme: str = "divergence_free",
) -> DamBreakConfig:
    """Return the cavity configuration; defaults are the Re=1000 benchmark.

    Cavity length and lid speed are both one, so Re = UL/nu and the default
    nu = 1e-3 gives Re = 1000. The step size is CFL-limited by the lid rather
    than by the fluid, which starts at rest: 0.4*d/U.

    ``viscosity`` is the fluid coefficient. An Akinci wall enforces no-slip
    through the Adami et al. (2012) mirrored wall velocity and couples at that
    same nu, so there is nothing to tune at the wall. Explicit
    ``standard`` viscosity is also diffusion-limited to dt < 0.125*h^2/nu, so
    a large nu wants the implicit ``weiler2018`` solver instead.

    ``vorticity_method`` defaults to off. A refinement model returns energy the
    viscous term is there to dissipate, so with it on the effective Reynolds
    number is no longer nu alone and the run stops being comparable to a
    Ghia et al. reference.
    """
    particle_diameter = particle_spacing(particles_per_axis, boundary_method)
    # An exactly integrated wall is the face itself: the first particle sits
    # half a spacing away from it. Akinci samples sit on the face and take up
    # that half spacing, so the fluid starts a full one away. `fluid_min` is
    # one spacing outside the first particle.
    margin = 0.5 * particle_diameter if boundary_method == "bender2019" else 0.0
    cfl_time_step = 0.4 * particle_diameter / LID_SPEED
    return DamBreakConfig(
        domain_min=(0.0, 0.0, -0.5 * particle_diameter),
        domain_max=(1.0, 1.0, 0.5 * particle_diameter),
        fluid_min=(-margin, -margin, -0.5 * particle_diameter),
        fluid_max=(1.0 + margin, 1.0 + margin, 0.5 * particle_diameter),
        fluid_counts=(particles_per_axis, particles_per_axis, 1),
        particle_diameter=particle_diameter,
        boundary_sample_distance=BOUNDARY_SPACING_FACTOR * particle_diameter,
        boundary_method=boundary_method,
        sim2d=True,
        density0=1000.0,
        gravity=(0.0, 0.0, 0.0),
        dt=cfl_time_step,
        cfl_factor=1.0,
        cfl_min_time_step_size=1.0e-5,
        cfl_max_time_step_size=cfl_time_step,
        viscosity_method=viscosity_method,
        # Viscosity_Standard's d*nu*(m_j/rho_j)*... discretisation carries
        # d = 2*(dim+2), so its coefficient is the kinematic viscosity itself.
        # Re = U*L/nu = 1000 at the default.
        viscosity=viscosity,
        # Unused by an Akinci wall: that is the Adami et al. (2012) no-slip
        # wall, which couples at the fluid nu with no free parameter. A
        # volume-map wall has no samples to mirror and this coefficient is its
        # only tangential coupling, so nu is forwarded for that path. It is
        # not a knob -- there is nothing to tune in a defined benchmark -- so
        # the scene does not expose it.
        boundary_viscosity=viscosity,
        vorticity_method=vorticity_method,
        vorticity_kinematic_viscosity=vorticity_kinematic_viscosity,
        # SPlisHSPlasH's 0.01% default is a 3-D figure. Every 2-D scene it
        # ships overrides it to 0.1 -- AnimationFields_2D (closed, gravity
        # free, driven) and AnimatedBody_2D (Akinci walls, animated body)
        # included. At h = 2d a 2-D particle has ~12 neighbours against ~35 in
        # 3-D, so the density estimate is far noisier and 0.01% sits under the
        # discretisation's own floor.
        max_density_error_percent=0.1,
        # A lid-driven cavity is closed and fully submerged: no free surface,
        # so incompressibility is two-sided and the pressure may go negative.
        # Under DFSPH's default one-sided clamp the lid sweeps the upstream
        # (top-left) corner and nothing pulls fluid back in, so that corner
        # voids out -- measured rho = 722 there within 50 steps.
        free_surface=False,
        # SPlisHSPlasH's own precomputed table is the 3-D kernel only, so its
        # 2-D scenes must use the analytic CubicKernel2D. This port tabulates
        # the 2-D kernel as well, so "precomputed_cubic" is valid here; it
        # trades ~0.01% of W(0) in table error for a cheaper evaluation.
        kernel_method=kernel_method,
        gradient_correction=gradient_correction,
        scheme=scheme,
        output_dir=output_dir,
    )


def create_simulation(
    output_dir: str = "outputs/lid_driven_cavity",
    *,
    precision: str = "f32",
    particles_per_axis: int = PARTICLES_PER_AXIS,
    vorticity_method: str = "none",
    vorticity_kinematic_viscosity: float = 0.05,
    viscosity_method: str = "morris1997",
    kernel_method: str = "cubic",
    boundary_method: str = "bender2019",
    gradient_correction: bool = False,
    scheme: str = "divergence_free",
) -> DFSPH:
    def build_boundary_bodies(native, scene):
        def box_surface(closed_faces):
            # A volume map represents the solid analytically, so it takes no
            # sample sheets; Akinci needs its walls sampled.
            if boundary_method == "bender2019":
                return native.create_bender_box_boundary_surface(
                    scene.domain_minimum,
                    scene.domain_maximum,
                    scene.boundary_map_parameters,
                    closed_faces,
                )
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
        # A volume-map lid ends where the side walls begin (2: another body
        # continues there); the corners belong to the walls.
        side = 2 if boundary_method == "bender2019" else 0
        lid = box_surface([side, side, 0, 1, 0, 0])

        if boundary_method != "bender2019":
            samples = np.asarray(
                lid.akinci_boundary_particles, dtype=float
            ).reshape(-1, 3)
            world_x = samples[:, 0] + lid.position[0]
            margin = 0.5 * scene.boundary_particle_spacing
            interior = (world_x > scene.domain_minimum[0] + margin) & (
                world_x < scene.domain_maximum[0] - margin
            )
            lid.akinci_boundary_particles = samples[interior].reshape(-1).tolist()
        # SPlisHSPlasH's isAnimated: prescribed motion rather than solved-for.
        # It keeps the lid's Akinci volumes out of the static walls' kernel sum
        # (Simulation::updateBoundaryVolume) and puts the lid speed into the
        # CFL bound, which is what actually limits the step here.
        lid.animated = True
        lid.velocity = (LID_SPEED, 0.0, 0.0)
        return [walls, lid]

    simulation = DFSPH.create_with_boundary_bodies(
        build_configuration(
            output_dir,
            particles_per_axis=particles_per_axis,
            vorticity_method=vorticity_method,
            vorticity_kinematic_viscosity=vorticity_kinematic_viscosity,
            viscosity_method=viscosity_method,
            kernel_method=kernel_method,
            boundary_method=boundary_method,
            gradient_correction=gradient_correction,
            scheme=scheme,
        ),
        build_boundary_bodies,
        precision=precision,
    )
    # A closed gravity-free box cannot compact itself to rest density the way a
    # free-surface scene does, so the sampling has to be the rest state. This
    # measures the assembled simulation rather than modelling the wall, so it
    # calibrates whichever boundary model the scene built.
    # The density estimator does not return rho0 on the sampled lattice; left
    # uncorrected that constant offset eats most of DFSPH's error budget and
    # doubles the pressure iterations. No particle is moved by this.
    calibrate_rest_density(simulation, verbose=True)
    return simulation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--end-time", type=float, default=100.0)
    parser.add_argument("--output-dir", default="outputs/lid_driven_cavity")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument(
        "--particles-per-axis", type=int, default=PARTICLES_PER_AXIS
    )
    parser.add_argument(
        "--vorticity", choices=("none", "liu2021"), default="none"
    )
    parser.add_argument("--vorticity-viscosity", type=float, default=0.05)
    parser.add_argument(
        "--viscosity-model",
        choices=(
            "standard",
            "weiler2018",
            "bender2017",
            "takahashi2015",
            "morris1997",
        ),
        default="morris1997",
    )
    parser.add_argument(
        "--kernel", choices=("cubic", "precomputed_cubic"), default="cubic"
    )
    parser.add_argument(
        "--boundary", choices=("akinci2012", "bender2019"), default="bender2019"
    )
    parser.add_argument(
        "--scheme", choices=("dfsph", "divergence_free"), default="divergence_free"
    )
    parser.add_argument(
        "--gradient-correction",
        action="store_true",
        help=(
            "Enable the opt-in linearized RKPM gradient correction "
            "(Westhofen, Jeske & Bender, SCA 2023) for viscosity/vorticity."
        ),
    )
    arguments = parser.parse_args()

    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = build_configuration(
        arguments.output_dir,
        particles_per_axis=arguments.particles_per_axis,
        vorticity_method=arguments.vorticity,
        vorticity_kinematic_viscosity=arguments.vorticity_viscosity,
        viscosity_method=arguments.viscosity_model,
        kernel_method=arguments.kernel,
        boundary_method=arguments.boundary,
        gradient_correction=arguments.gradient_correction,
        scheme=arguments.scheme,
    )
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
        arguments.output_dir,
        precision=arguments.precision,
        particles_per_axis=arguments.particles_per_axis,
        vorticity_method=arguments.vorticity,
        vorticity_kinematic_viscosity=arguments.vorticity_viscosity,
        viscosity_method=arguments.viscosity_model,
        kernel_method=arguments.kernel,
        boundary_method=arguments.boundary,
        gradient_correction=arguments.gradient_correction,
        scheme=arguments.scheme,
    ) as simulation:
        print(
            f"particles={len(simulation.positions)} Re=1000 "
            f"dt_initial={simulation.dt:.8f} "
            f"dt_max={configuration.cfl_max_time_step_size:.8f} "
            f"precision={arguments.precision} "
            f"kernel={arguments.kernel} "
            f"viscosity={arguments.viscosity_model} "
            f"boundary={arguments.boundary} "
            f"vorticity={arguments.vorticity}"
            f"(nu_omega={arguments.vorticity_viscosity:g}) "
            f"gradient_correction={arguments.gradient_correction}",
            flush=True,
        )
        while (
            (arguments.steps is None or simulation.step_index < arguments.steps)
            and simulation._time < arguments.end_time
        ):
            remaining_time = arguments.end_time - simulation._time
            # A trailing step shorter than the CFL floor is not worth taking,
            # and a zero-length one is destructive: DFSPH divides by dt^2, so
            # dt = 0 turns the pressure multipliers into infinities and
            # corrupts the final state. Stop instead of stepping.
            if remaining_time <= configuration.cfl_min_time_step_size:
                break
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
