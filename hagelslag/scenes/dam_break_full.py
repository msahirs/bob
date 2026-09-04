"""Full-resolution SPlisHSPlasH-style dam break, water-like settings.

The initial layout follows the supplied ``DamBreakModel.json``: a 4:3:1.5
closed container and a cubic fluid column in its lower-left region.  The
fluid block deliberately does *not* touch the container at startup.  Its
first particle centres are four particle diameters from the x/y walls and six
diameters from the z walls.  The extra x/y clearance is necessary with this
run's existing 20³ interpolated volume map: it ensures that its boundary
volume is identically zero at t=0, avoiding an artificial wall-pressure spike
before the dam breaks.

``particle_count`` is the count on every fluid-block axis, so the run has
exactly ``particle_count ** 3`` fluid particles.  Every --save-every'th
step's positions/velocities/densities/pressure are saved to disk (streamed
one frame at a time, not buffered in memory; the final step is always saved)
for later offline rendering. Pass --with-cube to drop a lighter-than-water
rigid cube into the open region; its trajectory is tracked every step and
saved alongside the fluid snapshots regardless of --save-every.

Run:
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_full
    OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_full --with-cube
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import BoxGeometry, DamBreakConfig, RigidBodyDefinition
from ..simulation import DFSPH

# Container extent as multiples of the fluid-block side. The reference
# DamBreakModel.json uses 4:3:1.5; the height is trimmed to 2.5 here so the fluid
# occupies more of the frame -- at 3.0 the block tops out at ~35% of the box
# height and the run reads as a few small particles in a large empty volume.
DOMAIN_EXTENT = (4.0, 2.5, 1.5)

CUBE_SIZE = (0.15, 0.15, 0.15)
# Rests on the floor at 60% along x, centered in z; density < water (1000) so
# it floats once the wave reaches it.
CUBE_CENTER = (0.60 * (DOMAIN_EXTENT[0] * 0.7175), 0.5 * CUBE_SIZE[1],
               0.5 * (DOMAIN_EXTENT[2] * 0.7175))
CUBE_DENSITY = 500.0


def build_config(output_dir: str, dt: float, particle_count: int, with_cube: bool,
                 z_sort: int | None = None,
                 viscosity_method: str = "weiler2018") -> DamBreakConfig:
    """Build the source-aligned dam break with exactly count³ particles.

    ``0.7175`` is the fluid-block side used by the requested reference run.
    The container dimensions are the SPlisHSPlasH scene dimensions scaled by
    that side.  Boundary-map resolution is intentionally left at the existing
    configuration default; this scene builder does not change it.
    """
    if particle_count <= 0:
        raise ValueError("particle_count must be positive")

    fluid_side = 0.7175
    particle_diameter = fluid_side / (particle_count + 1)
    domain_max = tuple(k * fluid_side for k in DOMAIN_EXTENT)
    # SPlisHSPlasH creates particles one diameter inside the FluidBlock.  With
    # this run's unchanged 20³ volume map, place the block three diameters from
    # the x/y walls so the first centres are 4d from them.  A source-style 2d
    # centre clearance activates the interpolated map at t=0.  The source
    # scene's 6d z clearance is already safely outside that interpolation band.
    fluid_min = (
        3.0 * particle_diameter,
        3.0 * particle_diameter,
        5.0 * particle_diameter,
    )
    fluid_max = tuple(fluid_min[axis] + fluid_side for axis in range(3))
    fluid_counts = (particle_count, particle_count, particle_count)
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
        # Weiler et al. (2018), the implicit Laplacian model, is the benchmark
        # configuration. The scene previously left this unset and so inherited
        # the config default of "standard" (Mueller 2003, explicit).
        viscosity_method=viscosity_method,
        density0=1000.0,
        dt=dt,
        # The supplied SPlisHSPlasH scene uses adaptive CFL stepping.  ``dt``
        # is the upper bound requested for this run, not a forced fixed step.
        # DamBreakModel.json sets "cflFactor": 1, which is also the bound stated
        # in [BK17] Section 3.1: dt <= 0.4 * d / ||v_max||, with no extra factor.
        # (SPlisHSPlasH's *library* default is 0.5; the scene overrides it.)
        cfl_factor=1.0,
        cfl_min_time_step_size=0.0001,
        cfl_max_time_step_size=dt,
        # Matched to the supplied DamBreakModel.json.  Every one of these was
        # previously set harder than the reference scene, which is what drove the
        # pressure solve to its iteration cap:
        #   bnd. viscosity 1e-6  -> 0.0    (m_boundaryViscosity defaults to 0)
        #   maxError       0.01% -> 0.05%  (scene "maxError": 0.05)
        #   maxIterations  32    -> 100    (scene "maxIterations": 100)
        #
        # viscosity is deliberately kept at 1e-3 rather than the reference
        # scene's 1e-2: this is an XSPH damping constant, not a kinematic
        # viscosity (water is ~1e-6 m^2/s), and 1e-2 visibly over-damps the
        # splash.  The cost is that less damping leaves more velocity divergence
        # for the pressure solve, so expect a higher max_v, a correspondingly
        # smaller CFL step, and more solver iterations than the reference scene.
        viscosity=1.0e-3,
        boundary_viscosity=0.0,
        # The 1e-2 default is a *relative* tolerance the implicit solve can
        # already satisfy at zero iterations, in which case the viscosity model
        # contributes nothing at all and the non-pressure phase is not worth
        # measuring. 1e-6 makes it actually solve.
        max_viscosity_error=1.0e-6,
        max_pressure_iterations=100,
        max_divergence_iterations=100,
        max_density_error_percent=0.05,
        max_divergence_error_percent=0.1,
        rigid_bodies=rigid_bodies,
        output_dir=output_dir,
        **({} if z_sort is None else {"steps_per_z_sort": z_sort}),
    )


def run(
    steps: int | None,
    dt: float,
    output_dir: str,
    log_every: int,
    particle_count: int,
    with_cube: bool,
    save_every: int = 1,
    end_time: float | None = None,
    timing: bool = False,
    z_sort: int | None = None,
    viscosity_method: str = "weiler2018",
    precision: str = "f64",
) -> None:
    config = build_config(output_dir, dt, particle_count, with_cube, z_sort,
                          viscosity_method)

    sim = DFSPH(config, precision=precision)
    # DFSPH used to delegate to a separate time-step object; the per-step
    # report, dt and rigid-body state all live on the simulation itself now.
    time_step = sim

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2))

    cube_index = 1 if with_cube else None  # body 0 is the container, body 1 is the cube.
    n_particles = len(time_step.positions)
    target = f"T={end_time:.3f}s" if end_time is not None else f"steps={steps}"
    print(
        f"particles={n_particles} {target} dt_max={dt} precision={precision} "
        f"visc={config.viscosity_method}({config.viscosity},err={config.max_viscosity_error}) "
        f"with_cube={with_cube} output_dir={out}",
        flush=True,
    )

    timing_samples: list[dict[str, float]] = []
    cube_trajectory: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    sim_wall_t0 = time.perf_counter()
    sim_time = 0.0
    step = 0
    n_snapshots = 0
    while (steps is None or step < steps) and (end_time is None or sim_time < end_time):
        is_final_time_step = False
        if end_time is not None:
            remaining = end_time - sim_time
            next_dt = float(np.asarray(time_step.dt))
            if remaining <= next_dt:
                # Preserve adaptive CFL stepping while making the final step
                # exactly reach the requested physical end time.
                time_step.dt = remaining
                is_final_time_step = True
        step += 1
        state = sim.step()
        report = time_step.last_step_report
        if timing and time_step.last_step_stats is not None:
            timing_samples.append(dict(time_step.last_step_stats))
        dt_used = report.dt_used if report is not None else float(state.time)
        sim_time += dt_used

        cube_pos = cube_rot = None
        if cube_index is not None:
            cube_pos = np.asarray(time_step.rigid_body_positions[cube_index], dtype=np.float32)
            cube_rot = np.asarray(time_step.rigid_body_rotations[cube_index], dtype=np.float32)
            cube_trajectory.append((step, sim_time, cube_pos.copy(), cube_rot.copy()))

        is_final_step = is_final_time_step or (steps is not None and step == steps)
        # The final step is always written, including under --save-every 0.
        # Benchmarking wants no periodic I/O polluting the timings, but it
        # still needs an end state to diff against when checking that an
        # optimisation left the physics alone.
        if is_final_step or (save_every > 0 and step % save_every == 0):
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
            n_snapshots += 1

        if log_every > 0 and (step % log_every == 0 or step == 1 or is_final_step):
            elapsed = time.perf_counter() - sim_wall_t0
            max_v = float(report.max_velocity) if report is not None else 0.0
            cube_info = (
                f"cube=({cube_pos[0]:.3f},{cube_pos[1]:.3f},{cube_pos[2]:.3f})  "
                if cube_pos is not None
                else ""
            )
            # Solver convergence belongs in the step log: max_v alone cannot
            # distinguish a converged step from one that hit max_iterations and
            # gave up, which is the difference between a stable run and a run
            # that is quietly being rescued by the CFL controller.
            conv = (
                f"p_it={report.pressure.iterations:2d} "
                f"p_err={report.pressure_actual_percent:.4f}% "
                f"d_it={report.divergence.iterations:2d} "
                f"d_err={report.divergence_actual_percent:.4f}%  "
                if report is not None
                else ""
            )
            print(
                f"step {step:5d}  t={sim_time:6.3f}s  dt={dt_used:.5f}  {cube_info}"
                f"{conv}max_v={max_v:.3f}  wall={elapsed:7.1f}s",
                flush=True,
            )
            if timing and time_step.last_step_stats is not None:
                from ..report import DFSPHStepReport

                print(DFSPHStepReport.format_timing_line(time_step.last_step_stats), flush=True)

    if cube_trajectory:
        np.savez_compressed(
            out / "cube_trajectory.npz",
            steps=np.asarray([s for s, _, _, _ in cube_trajectory], dtype=np.int32),
            times=np.asarray([t for _, t, _, _ in cube_trajectory], dtype=np.float64),
            positions=np.asarray([p for _, _, p, _ in cube_trajectory], dtype=np.float32),
            rotations=np.asarray([r for _, _, _, r in cube_trajectory], dtype=np.float32),
        )

    if timing_samples:
        from ..report import DFSPHStepReport

        print(DFSPHStepReport.summarise_timing(timing_samples), flush=True)

    total_wall = time.perf_counter() - sim_wall_t0
    print(f"\n=== done: {step} steps, T={sim_time:.6f}s, {total_wall/60:.1f} min wall time ===", flush=True)
    extra = " + cube_trajectory.npz" if cube_trajectory else ""
    print(f"wrote {n_snapshots} snapshots{extra} + config.json to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-res dam break, optional floating cube.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--end-time", type=float, default=None, help="Run adaptively until this physical time.")
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--particle-count", type=int, default=60, help="Particles per axis (particle_count^3 total).")
    parser.add_argument("--output-dir", type=str, default="outputs/dam_break_full")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1, help="Save a snapshot every N steps (final step always saved).")
    parser.add_argument("--with-cube", action="store_true", help="Drop a lighter-than-water rigid cube into the flood region.")
    parser.add_argument("--timing", action="store_true", help="Log the solver's per-phase native timing breakdown.")
    parser.add_argument("--z-sort", type=int, default=None, help="Override steps_per_z_sort.")
    parser.add_argument("--viscosity-method", type=str, default="weiler2018",
                        help="Viscosity model; the benchmark baseline is weiler2018.")
    parser.add_argument("--precision", type=str, default="f64",
                        choices=("f32", "f64"),
                        help="Solver precision; the benchmark baseline is f64.")
    args = parser.parse_args()
    run(
        None if args.end_time is not None else args.steps,
        args.dt,
        args.output_dir,
        args.log_every,
        args.particle_count,
        args.with_cube,
        args.save_every,
        args.end_time,
        args.timing,
        args.z_sort,
        args.viscosity_method,
        args.precision,
    )


if __name__ == "__main__":
    main()
