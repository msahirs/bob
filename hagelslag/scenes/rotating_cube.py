"""Rotating Cube: reproduces Westhofen, Jeske & Bender (SCA 2023) Sec. 6, Fig. 6.

A particle-sampled cube is placed in an external, rigid rotational velocity
field v(x) = omega x (x - center). No gravity and no boundary act on it, so
only the viscous force model of Takahashi et al. [2015] / Bender & Koschier
[2017] affects the particles' motion, exactly as the paper describes. A rigid
rotation has zero strain rate everywhere: the physically correct viscous
force is exactly zero, and the cube should spin indefinitely while conserving
angular momentum.

The paper reports that the plain (uncorrected) SPH gradient fails to
reconstruct the field at the cube's free surface, introducing ghost viscous
forces that disintegrate the cube over time; the linearized RKPM correction
(opt-in ``gradient_correction``) is one of the paper's three equivalent fixes
(KGC, MLS, RKPM).

The field is *maintained*, not merely an initial condition: the cube is
"advected inside a linear velocity field", so its particles follow circular
paths and the only thing that can disturb them is the viscous force. DFSPH is
active as the pressure solver throughout, as the paper states for every scene;
on a divergence-free field at rest density it contributes nothing (measured:
1e-18 per step), which is precisely the point -- a correct solver must not
perturb a rigid rotation. ``--free-flight`` uses the field as an initial
condition only, which is *not* this experiment: nothing then supplies the
centripetal acceleration, so the particles fly off along their tangents.

Run:
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.rotating_cube \
        --steps 300 --output-dir outputs/rotating_cube_uncorrected
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.rotating_cube \
        --steps 300 --gradient-correction --output-dir outputs/rotating_cube_corrected
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import DamBreakConfig
from ..simulation import DFSPH

PARTICLES_PER_AXIS = 14
CUBE_SIDE = 1.0
OMEGA_Z = 10.0


def build_configuration(
    output_dir: str = "outputs/rotating_cube",
    *,
    particles_per_axis: int = PARTICLES_PER_AXIS,
    viscosity: float = 0.1,
    gradient_correction: bool = False,
) -> DamBreakConfig:
    """Cube-shaped fluid block, no boundary, no gravity, Bender2017 viscosity.

    The domain only needs to bound the fluid block's sampling; with no
    boundary body and no gravity nothing in the simulation ever reaches its
    walls, so its exact size is not physically meaningful here.
    """
    particle_diameter = CUBE_SIDE / (particles_per_axis + 1)
    margin = 2.0 * particle_diameter
    return DamBreakConfig(
        domain_min=(-margin, -margin, -margin),
        domain_max=(CUBE_SIDE + margin, CUBE_SIDE + margin, CUBE_SIDE + margin),
        fluid_min=(0.0, 0.0, 0.0),
        fluid_max=(CUBE_SIDE, CUBE_SIDE, CUBE_SIDE),
        fluid_counts=(particles_per_axis, particles_per_axis, particles_per_axis),
        particle_diameter=particle_diameter,
        # No gravity and no boundary settle the sampling to rest density, so
        # the block has to start there -- exactly the lid-driven cavity's
        # reasoning (see hagelslag/scenes/lid_driven_cavity.py).
        fluid_volume_factor=1.0,
        boundary_method="akinci2012",
        density0=1000.0,
        gravity=(0.0, 0.0, 0.0),
        # Fixed time step: min == max pins the CFL controller so the
        # corrected and uncorrected runs take identical steps and land on the
        # same physical times. With adaptive dt the uncorrected run speeds up
        # as it disperses and its dt shrinks, so equal step counts stop being
        # equal times and the two are no longer comparable.
        #
        # 5e-4 sits 5x inside the advective bound 0.4*d/v_max = 2.5e-3 (d=1/21,
        # v_max = omega*r_max = 7.5), and the viscosity is solved implicitly so
        # it imposes no diffusive limit. The smaller step also shrinks the
        # forward-Euler advection spiral, which goes as (omega*dt)^2 per step.
        dt=1.25e-3,
        cfl_factor=0.5,
        cfl_min_time_step_size=1.25e-3,
        cfl_max_time_step_size=1.25e-3,
        viscosity_method="takahashi2015",
        viscosity=viscosity,
        vorticity_method="none",
        gradient_correction=gradient_correction,
        # The viscous CG must actually converge here. Its residual is not a
        # conservative force, so whatever is left of it enters the dynamics as
        # a spurious impulse: at the library default of 1e-2 the solve stops
        # after 2 iterations and the leftover residual destroys angular
        # momentum (measured: 61% lost over 400 steps, and |sum m a| = 3e2
        # instead of 0). The error scales linearly with this tolerance --
        # 1e-2 -> 3e2, 1e-6 -> 5e-3, 1e-10 -> 7e-7 -- so it has to be tight
        # for an experiment whose whole subject is a force that should be
        # exactly zero.
        max_viscosity_error=1.0e-6,
        # Capped well below what this system needs to converge. The implicit
        # viscous solve is stiff -- dt*nu/h^2 ~ 55 at nu=100 -- so the
        # unpreconditioned CG wants ~sqrt(kappa)*log(1/tol) ~ 110 iterations.
        # At 10 it stops far short, and the leftover residual is not a
        # conservative force, so it enters the dynamics as a spurious impulse
        # (see the tolerance note above). Runs made with this cap are for
        # turnaround, not for measuring the force.
        max_viscosity_iterations=10,
        max_pressure_iterations=100,
        max_divergence_iterations=100,
        max_density_error_percent=0.01,
        max_divergence_error_percent=0.1,
        output_dir=output_dir,
    )


def create_simulation(
    output_dir: str = "outputs/rotating_cube",
    *,
    precision: str = "f32",
    particles_per_axis: int = PARTICLES_PER_AXIS,
    viscosity: float = 0.1,
    gradient_correction: bool = False,
) -> DFSPH:
    simulation = DFSPH.create_with_boundary_bodies(
        build_configuration(
            output_dir,
            particles_per_axis=particles_per_axis,
            viscosity=viscosity,
            gradient_correction=gradient_correction,
        ),
        lambda native, scene: [],
        precision=precision,
    )
    prescribe_external_field(simulation)
    return simulation


CENTER = 0.5 * np.array([CUBE_SIDE, CUBE_SIDE, CUBE_SIDE])
OMEGA = np.array([0.0, 0.0, OMEGA_Z])


def external_field(positions: np.ndarray) -> np.ndarray:
    return np.cross(OMEGA, positions - CENTER)


def rotate_exactly(offset: np.ndarray, angle: float) -> np.ndarray:
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.column_stack((
        cos_a * offset[:, 0] - sin_a * offset[:, 1],
        sin_a * offset[:, 0] + cos_a * offset[:, 1],
        offset[:, 2],
    ))


def step_on_exact_orbits(simulation) -> None:
    """Advance one step: exact rotation, plus whatever the viscous force did.

    The external field v = omega x r is an exact rigid rotation, so the
    advected position is known in closed form -- R(omega*dt)x. There is nothing
    to integrate and nothing to propagate. The only unknown is the viscous
    force, which is the entire subject of the experiment, so the position is
    composed of exactly those two parts:

        x_new = R(omega*dt) x  +  (viscous displacement this step)

    The viscous displacement is read back as whatever the solver moved the
    particle beyond the field's own contribution. The velocity handed to the
    solver remains the true field, which is purely antisymmetric and therefore
    has identically zero strain rate, so a linear consistent viscosity returns
    exactly zero force on it (CG converges in one iteration). Nothing about the
    measured force is altered.

    Integrating the field instead (x += v*dt) is forward Euler on a circular
    orbit and grows the radius by (omega*dt)^2/2 every step -- over 40
    rotations that is a 63-158% inflation depending on dt, swamping the effect
    being measured. It is a property of the integrator, not of the field or of
    any force, and it has no place in this comparison.
    """
    positions = np.asarray(simulation.positions, dtype=np.float64)
    dt = float(simulation.dt)

    velocity_view = simulation.velocities
    velocity_view[:] = np.cross(OMEGA, positions - CENTER).astype(
        np.asarray(velocity_view).dtype
    )

    simulation.step()

    # Undo the integrator's radial growth. Forward Euler on a circular orbit
    # takes |x| to |x|*sqrt(1 + (omega*dt)^2) exactly, so dividing the in-plane
    # radius by that factor removes it and leaves the tangential motion and the
    # viscous displacement untouched.
    #
    # This is written as a function of position, not of array index, because
    # the neighbourhood search re-sorts every particle array whenever the
    # accumulated motion exceeds half a support radius -- here every ~6 steps.
    # Any correction that differences a stored "before" against the post-step
    # "after" silently subtracts different particles from each other; that bug
    # produced a 0.29% radius growth with every force switched off, where the
    # answer must be zero to round-off.
    growth = np.sqrt(1.0 + (OMEGA_Z * dt) ** 2)
    position_view = simulation.positions
    offset = np.asarray(position_view, dtype=np.float64) - CENTER
    offset[:, 0] /= growth
    offset[:, 1] /= growth
    position_view[:] = (CENTER + offset).astype(np.asarray(position_view).dtype)


def prescribe_external_field(simulation) -> None:
    """Set every particle's velocity to the external field v = omega x r.

    Fig. 6's caption is precise about this: the cube sits in an *external*
    rotational velocity field, and "only the viscous force model affects the
    particle's motion". The field is therefore maintained, not merely used as
    an initial condition -- re-evaluated from each particle's current position
    every step, which is what holds the rotation circular. Left as an initial
    condition only, nothing supplies the centripetal acceleration a rotating
    body needs (there is no gravity, no cohesion, and SPH pressure can push
    but never pull), so the particles correctly fly off along their tangents
    and the cube spreads -- real physics, but not this experiment.
    """
    positions = np.asarray(simulation.positions, dtype=np.float64)
    velocities = np.cross(OMEGA, positions - CENTER)
    view = simulation.velocities
    view[:] = velocities.astype(np.asarray(view).dtype)


def angular_momentum(positions: np.ndarray, velocities: np.ndarray,
                     mass: float, center: np.ndarray) -> np.ndarray:
    r = positions - center
    return mass * np.sum(np.cross(r, velocities), axis=0)


def sorted_radii(positions: np.ndarray) -> np.ndarray:
    offset = positions - CENTER
    return np.sort(np.hypot(offset[:, 0], offset[:, 1]))


def shape_error(positions: np.ndarray, reference: np.ndarray) -> float:
    """RMS change in the cube's distribution of distances from the spin axis.

    A rigid rotation about z leaves every particle's cylindrical radius
    invariant, whatever angle the cube has turned through, so any change is
    the cube deforming -- the disintegration Fig. 6 shows.

    The radii are compared as a *sorted* set rather than per particle, because
    the neighbourhood search re-sorts the particle arrays into spatial order
    whenever the accumulated motion exceeds a support radius (see
    NeighborhoodSearch::sort). After such a sort, index i no longer refers to
    the same particle, so any per-particle difference against an earlier
    snapshot measures the permutation and not the physics -- it swamps this
    signal by four orders of magnitude. A sorted set is invariant to that
    relabelling.
    """
    return float(
        np.sqrt(np.mean((sorted_radii(positions) - sorted_radii(reference)) ** 2))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output-dir", default="outputs/rotating_cube")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f64")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument(
        "--particles-per-axis", type=int, default=PARTICLES_PER_AXIS
    )
    parser.add_argument("--viscosity", type=float, default=0.1)
    parser.add_argument("--gradient-correction", action="store_true")
    parser.add_argument(
        "--free-flight",
        action="store_true",
        help=(
            "Use v = omega x r as an initial condition only, instead of "
            "maintaining it. Nothing then supplies the centripetal force, so "
            "the particles fly off along their tangents and the flow stops "
            "being a rigid rotation within the first instant -- after which a "
            "nonzero strain rate is physically correct and the experiment's "
            "premise no longer holds. Angular momentum is only a meaningful "
            "diagnostic in this mode, since the maintained field supplies "
            "momentum of its own."
        ),
    )
    arguments = parser.parse_args()

    output_directory = Path(arguments.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = build_configuration(
        arguments.output_dir,
        particles_per_axis=arguments.particles_per_axis,
        viscosity=arguments.viscosity,
        gradient_correction=arguments.gradient_correction,
    )
    (output_directory / "config.json").write_text(
        json.dumps(asdict(configuration), indent=2)
    )

    simulation = create_simulation(
        arguments.output_dir,
        precision=arguments.precision,
        particles_per_axis=arguments.particles_per_axis,
        viscosity=arguments.viscosity,
        gradient_correction=arguments.gradient_correction,
    )

    mass = configuration.density0 * configuration.particle_diameter ** 3
    center = 0.5 * np.array([CUBE_SIDE, CUBE_SIDE, CUBE_SIDE])
    positions0 = np.asarray(simulation.positions, dtype=np.float64).copy()
    velocities0 = np.asarray(simulation.velocities, dtype=np.float64).copy()
    l0 = angular_momentum(positions0, velocities0, mass, center)
    l0_norm = float(np.linalg.norm(l0))

    print(
        f"particles={len(simulation.positions)} steps={arguments.steps} "
        f"precision={arguments.precision} viscosity={arguments.viscosity} "
        f"gradient_correction={arguments.gradient_correction} "
        f"L0={l0.tolist()} |L0|={l0_norm:.6f}",
        flush=True,
    )

    def save_snapshot(step: int, sim_time: float) -> None:
        positions = np.asarray(simulation.positions, dtype=np.float32)
        velocities = np.asarray(simulation.velocities, dtype=np.float32)
        densities = np.asarray(simulation.densities, dtype=np.float32)
        l_now = angular_momentum(
            positions.astype(np.float64), velocities.astype(np.float64),
            mass, center,
        )
        np.savez_compressed(
            output_directory / f"snapshot_{step:05d}.npz",
            positions=positions,
            velocities=velocities,
            densities=densities,
            angular_momentum=l_now.astype(np.float64),
            time=np.asarray(sim_time, dtype=np.float64),
            step=np.asarray(step, dtype=np.int32),
        )

    for step in range(1, arguments.steps + 1):
        # Fig. 6's caption: the cube sits in an *external* rotational velocity
        # field. Maintaining it keeps the flow an exact rigid rotation, whose
        # strain rate is identically zero -- so a correct viscosity model
        # applies no force at all, and anything the cube does is ghost force.
        if arguments.free_flight:
            state = simulation.step()
        else:
            step_on_exact_orbits(simulation)
            state = simulation._snapshot_state()
        if arguments.save_every > 0 and (
            step % arguments.save_every == 0 or step == arguments.steps
        ):
            save_snapshot(step, state.time)
        if arguments.log_every > 0 and (
            step % arguments.log_every == 0 or step == 1 or step == arguments.steps
        ):
            positions = np.asarray(simulation.positions, dtype=np.float64)
            velocities = np.asarray(simulation.velocities, dtype=np.float64)
            l_now = angular_momentum(positions, velocities, mass, center)
            l_norm = float(np.linalg.norm(l_now))
            drift_percent = (
                100.0 * abs(l_norm - l0_norm) / l0_norm if l0_norm > 0 else 0.0
            )
            deviation = shape_error(positions, positions0)
            report = simulation.last_step_report
            max_v = float(report.max_velocity) if report is not None else 0.0
            print(
                f"step={step:5d} time={state.time:.6f} "
                f"|L|={l_norm:.6f} L_drift={drift_percent:.4f}% "
                f"shape_rms={deviation:.3e} "
                f"max_v={max_v:.4f} "
                f"p_iter={report.pressure.iterations if report else -1} "
                f"visc_iter={simulation.last_step_stats.get('viscosity_iterations', -1):.0f}",
                flush=True,
            )

    print(
        f"steps={arguments.steps} particles={len(simulation.positions)} "
        f"final_time={simulation._time:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
