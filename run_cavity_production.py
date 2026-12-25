"""Production lid-driven cavity run at Re = 1000.

Logs the three things that decide whether the run is trustworthy -- pressure
iterations, density against the solver's own tolerance, and the near-lid
velocity profile against Ghia -- and drops a snapshot periodically so the run
can be analysed (or salvaged) without waiting for it to finish.

The BC check is the near-lid profile at Ghia's own stations rather than an
absolute slip number at y = 1: a fluid-only kernel probe at the wall is centred
roughly 1.3 particle diameters inside the fluid, where Ghia's u has already
fallen to ~0.86, so a threshold there grades the boundary layer instead of the
boundary condition.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cavity_reference import (
    centreline_profiles,
    combined_rms,
    ghia_profile,
    rms_error,
    velocity_at,
)
from hagelslag.scenes.lid_driven_cavity import create_simulation, particle_spacing

REYNOLDS = 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--particles-per-axis", type=int, default=447)
    ap.add_argument("--end-time", type=float, default=150.0)
    ap.add_argument("--vorticity", default="none")
    ap.add_argument("--boundary", default="bender2019")
    ap.add_argument("--viscosity-model", default="weiler2018")
    ap.add_argument("--scheme", default="divergence_free")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "run.log"
    log = open(log_path, "a", buffering=1)

    def say(message: str) -> None:
        print(message, flush=True)
        log.write(message + "\n")

    diameter = particle_spacing(args.particles_per_axis, args.boundary)
    support_radius = 2.0 * diameter

    ghia_u = ghia_profile("u", REYNOLDS)
    ghia_v = ghia_profile("v", REYNOLDS)
    # The four stations below the lid itself, nearest first.
    lid_y, lid_u = (column[-5:-1][::-1] for column in ghia_u)
    ghia_extrema = (
        f"[Ghia {ghia_u[1].min():+.4f}@{ghia_u[0][ghia_u[1].argmin()]:.3f} "
        f"/ {ghia_v[1].min():+.4f} / {ghia_v[1].max():+.4f}]"
    )

    say(f"# cavity Re={REYNOLDS}  n={args.particles_per_axis} "
        f"({args.particles_per_axis ** 2} particles)  T={args.end_time}  "
        f"d={diameter:.6f}  h=2d={support_radius:.6f}  "
        f"vorticity={args.vorticity}  viscosity={args.viscosity_model}")
    say(f"# lid stations y={np.array2string(lid_y, precision=4)}  "
        f"Ghia u={np.array2string(lid_u, precision=4)}  "
        f"(depth below lid in d: "
        f"{np.array2string((1 - lid_y) / diameter, precision=1)})")

    with create_simulation(
        str(args.output_dir),
        precision="f64",
        particles_per_axis=args.particles_per_axis,
        vorticity_method=args.vorticity,
        viscosity_method=args.viscosity_model,
        boundary_method=args.boundary,
        scheme=args.scheme,
    ) as simulation:
        (args.output_dir / "config.json").write_text(
            json.dumps(asdict(simulation.config), indent=2)
        )
        density0 = simulation.config.density0
        say(f"particles={len(simulation.positions)} dt0={simulation.dt:.8f}")
        start = time.time()
        iterations: list[int] = []

        def snapshot() -> None:
            np.savez_compressed(
                args.output_dir / f"snapshot_{simulation.step_index:07d}.npz",
                positions=np.asarray(simulation.positions)[:, :2],
                velocities=np.asarray(simulation.velocities)[:, :2],
                densities=np.asarray(simulation.densities),
                time=np.asarray(simulation._time, dtype=np.float64),
                step=np.asarray(simulation.step_index, dtype=np.int64),
            )

        while simulation._time < args.end_time:
            remaining = args.end_time - simulation._time
            if remaining <= 1.0e-5:
                break
            if remaining <= simulation.dt:
                simulation.dt = remaining
            simulation.step()
            iterations.append(
                int(simulation.last_step_report.pressure.iterations)
            )

            if simulation.step_index % args.log_every == 0:
                positions = np.asarray(simulation.positions)[:, :2]
                velocities = np.asarray(simulation.velocities)[:, :2]
                density = np.asarray(simulation.densities)
                if not np.isfinite(density).all() or \
                        not np.isfinite(velocities).all():
                    say(f"ABORT step={simulation.step_index}: non-finite state")
                    snapshot()
                    raise SystemExit(2)

                error = np.abs(density / density0 - 1.0) * 100
                compression = np.maximum(density / density0 - 1.0, 0.0).mean() * 100
                recent = np.array(iterations[-args.log_every:], dtype=float)
                xs = np.linspace(0.25, 0.75, 11)
                near_lid = np.array([
                    np.nanmean([
                        velocity_at(positions, velocities, support_radius,
                                    (x, y))[0]
                        for x in xs])
                    for y in lid_y
                ])
                elapsed = time.time() - start
                rate = simulation._time / max(elapsed, 1e-9)
                eta = (args.end_time - simulation._time) / max(rate, 1e-9)
                say(f"t={simulation._time:8.3f} step={simulation.step_index:7d} "
                    f"dt={simulation.dt:.6f} "
                    f"p_iter={recent.mean():5.1f}(max{recent.max():4.0f}) "
                    f"|v|max={np.hypot(*velocities.T).max():.4f} "
                    f"rho: comp={compression:.4f}% "
                    f"mean|e|={error.mean():.4f}% "
                    f"p99.9={np.percentile(error, 99.9):.3f}% "
                    f"max={error.max():.2f}% "
                    f"| u@lid err="
                    f"{np.array2string(near_lid - lid_u, precision=3, floatmode='fixed')} "
                    f"| {elapsed / 60:.0f}min eta {eta / 60:.0f}min")

            if args.save_every > 0 and \
                    simulation.step_index % args.save_every == 0:
                snapshot()
                positions = np.asarray(simulation.positions)[:, :2]
                velocities = np.asarray(simulation.velocities)[:, :2]
                line, u_profile, v_profile = centreline_profiles(
                    positions, velocities, support_radius)
                rms_u = rms_error(ghia_u, line, u_profile)
                rms_v = rms_error(ghia_v, line, v_profile)
                say(f"    GHIA t={simulation._time:8.3f} "
                    f"rms={combined_rms(rms_u, rms_v):.4f} "
                    f"(u={rms_u:.4f} v={rms_v:.4f}) "
                    f"u_min={u_profile.min():+.4f}@y={line[u_profile.argmin()]:.3f} "
                    f"v_min={v_profile.min():+.4f} v_max={v_profile.max():+.4f} "
                    f"{ghia_extrema}")

        snapshot()
        counts = np.array(iterations, dtype=float)
        say(f"DONE steps={simulation.step_index} "
            f"p_iter mean={counts.mean():.2f} median={np.median(counts):.0f} "
            f"max={counts.max():.0f}  wall={(time.time() - start) / 60:.1f}min")
    log.close()


if __name__ == "__main__":
    main()
