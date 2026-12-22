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
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hagelslag.scenes.lid_driven_cavity import create_simulation, particle_spacing
from plot_cavity_streamlines import cubic_kernel_2d

DATA = Path(__file__).parent / "data"
RE_COLUMN = {100: 1, 400: 2, 1000: 3, 3200: 4, 5000: 5, 7500: 6, 10000: 7}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--particles-per-axis", type=int, default=447)
    ap.add_argument("--end-time", type=float, default=150.0)
    ap.add_argument("--vorticity", default="none")
    ap.add_argument("--boundary", default="bender2019")
    ap.add_argument("--viscosity-model", default="morris1997")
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

    ghia_u = np.loadtxt(DATA / "ghia1982_u_centreline.txt", comments="#")
    ghia_u = ghia_u[np.argsort(ghia_u[:, 0])]
    ghia_v = np.loadtxt(DATA / "ghia1982_v_centreline.txt", comments="#")
    ghia_v = ghia_v[np.argsort(ghia_v[:, 0])]
    lid_y, lid_u = ghia_u[-5:-1, 0][::-1], ghia_u[-5:-1, RE_COLUMN[1000]][::-1]

    def probe(positions, velocities, x, y):
        offset = positions - np.array([x, y])
        radius = np.hypot(offset[:, 0], offset[:, 1])
        near = radius < support_radius
        if not near.any():
            return np.nan, np.nan
        weight = cubic_kernel_2d(radius[near], support_radius)
        total = weight.sum()
        return ((weight @ velocities[near, 0]) / total,
                (weight @ velocities[near, 1]) / total)

    def centreline(positions, velocities, along, fixed, samples=201):
        axis = np.linspace(0.0, 1.0, samples)
        u = np.zeros(samples)
        v = np.zeros(samples)
        for i, a in enumerate(axis):
            x, y = (a, fixed) if along == 0 else (fixed, a)
            u[i], v[i] = probe(positions, velocities, x, y)
        return axis, u, v

    say(f"# cavity Re=1000  n={args.particles_per_axis} "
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

                error = np.abs(density / 1000.0 - 1.0) * 100
                compression = np.maximum(density / 1000.0 - 1.0, 0.0).mean() * 100
                recent = np.array(iterations[-args.log_every:], dtype=float)
                xs = np.linspace(0.25, 0.75, 11)
                near_lid = np.array([
                    np.nanmean([probe(positions, velocities, x, y)[0]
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
                y_axis, u_profile, _ = centreline(positions, velocities, 1, 0.5)
                x_axis, _, v_profile = centreline(positions, velocities, 0, 0.5)
                rms_u = np.sqrt(np.mean((
                    np.interp(ghia_u[:, 0], y_axis, u_profile)
                    - ghia_u[:, RE_COLUMN[1000]]) ** 2))
                rms_v = np.sqrt(np.mean((
                    np.interp(ghia_v[:, 0], x_axis, v_profile)
                    - ghia_v[:, RE_COLUMN[1000]]) ** 2))
                say(f"    GHIA t={simulation._time:8.3f} "
                    f"rms={np.sqrt((rms_u ** 2 + rms_v ** 2) / 2):.4f} "
                    f"(u={rms_u:.4f} v={rms_v:.4f}) "
                    f"u_min={u_profile.min():+.4f}@y={y_axis[u_profile.argmin()]:.3f} "
                    f"v_min={v_profile.min():+.4f} v_max={v_profile.max():+.4f} "
                    f"[Ghia -0.3829@0.172 / -0.5150 / +0.3710]")

        snapshot()
        counts = np.array(iterations, dtype=float)
        say(f"DONE steps={simulation.step_index} "
            f"p_iter mean={counts.mean():.2f} median={np.median(counts):.0f} "
            f"max={counts.max():.0f}  wall={(time.time() - start) / 60:.1f}min")
    log.close()


if __name__ == "__main__":
    main()
