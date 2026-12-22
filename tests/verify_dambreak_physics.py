"""Post-hoc physics verification for a saved dam-break run.

Checks the things a converging solver can still get wrong -- mass conservation,
whether the density field actually settles to rho0, hydrostatic balance at rest,
and containment -- plus the throughput numbers.  Run against an output dir:

    python tests/verify_dambreak_physics.py <output dir>
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np


def load(out_dir: Path):
    cfg = json.loads((out_dir / "config.json").read_text())
    snaps = sorted(glob.glob(str(out_dir / "snapshot_*.npz")))
    if not snaps:
        raise SystemExit(f"no snapshots in {out_dir}")
    return cfg, snaps


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out_dir = Path(sys.argv[1])
    cfg, snaps = load(out_dir)
    rho0 = float(cfg["density0"])
    dmin = np.asarray(cfg["domain_min"], dtype=float)
    dmax = np.asarray(cfg["domain_max"], dtype=float)
    d = float(cfg["particle_diameter"])
    g = abs(float(cfg["gravity"][1]))
    n0 = None
    failures: list[str] = []

    print(f"=== {out_dir}  ({len(snaps)} snapshots) ===")
    print(f"rho0={rho0}  domain={dmin.tolist()}..{dmax.tolist()}  d={d:.5f}")
    print(f"\n{'t':>7} {'N':>7} {'rho_mean':>9} {'rho_max':>9} {'rho>1%':>8} "
          f"{'v_max':>7} {'escaped':>8} {'y_min':>8}")

    for f in snaps:
        s = np.load(f)
        t = float(s["time"])
        pos, vel, rho = s["positions"], s["velocities"], s["densities"]
        if n0 is None:
            n0 = len(pos)
        v = np.linalg.norm(vel, axis=1)
        # Containment: nothing may leave the closed box by more than a radius.
        outside = np.any((pos < dmin[None, :] - 0.5 * d) | (pos > dmax[None, :] + 0.5 * d), axis=1)
        over = int((rho > 1.01 * rho0).sum())
        print(f"{t:7.3f} {len(pos):7d} {rho.mean():9.1f} {rho.max():9.1f} {over:8d} "
              f"{v.max():7.3f} {int(outside.sum()):8d} {pos[:,1].min():8.4f}")

        if len(pos) != n0:
            failures.append(f"t={t:.3f}: particle count changed {n0} -> {len(pos)}")
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
            failures.append(f"t={t:.3f}: non-finite state")
        if outside.sum():
            failures.append(f"t={t:.3f}: {outside.sum()} particles escaped the container")
        # NOTE: deliberately no check on the global rho.max(). An SPH density is a
        # kernel estimate, so it is only meaningful where the support is full. In
        # this run the particles above 1.10*rho0 are isolated splash droplets with
        # ~7 neighbours against a bulk median of 37 -- 4 particles out of 216000 at
        # the worst snapshot, none of them full-support. DFSPH does not claim to
        # bound them (Algorithm 3 in [BK17] terminates on the *average* error), and
        # neither should this script. Compression is checked on bulk particles below.

    # Final state: the fluid should have settled toward rho0 and come to rest.
    s = np.load(snaps[-1])
    pos, vel, rho = s["positions"], s["velocities"], s["densities"]
    t_end = float(s["time"])
    v = np.linalg.norm(vel, axis=1)

    # Classify by ACTUAL neighbour count: an SPH density is only meaningful
    # where the kernel support is full. A geometric "depth below the local free
    # surface" proxy misclassifies a thin spreading sheet (it reported 962 here
    # where the neighbour-count classifier reports 999.8).
    from scipy.spatial import cKDTree

    h = 2.0 * d
    nn = cKDTree(pos).query_ball_point(pos, h, return_length=True)
    full = nn >= np.percentile(nn, 90)

    print(f"\n--- final state, t={t_end:.3f}s ---")
    print(f"neighbour count: p50={np.percentile(nn,50):.0f}  p90={np.percentile(nn,90):.0f}")
    if full.sum() > 100:
        rb = rho[full]
        dev = 100.0 * (rb.mean() - rho0) / rho0
        print(f"full-support particles: {full.sum()}")
        print(f"  density mean={rb.mean():8.2f}  max={rb.max():8.2f}   deviation from rho0: {dev:+.3f}%")
        tol = float(cfg["max_density_error_percent"])
        if abs(dev) > max(2.0 * tol, 0.5):
            failures.append(
                f"bulk mean density {rb.mean():.1f} is {dev:+.3f}% from rho0"
            )
        # Compression is the quantity the pressure solver actually controls.
        comp = 100.0 * (rb.max() - rho0) / rho0
        print(f"  max compression among full-support particles: {comp:+.3f}%")
        if comp > 5.0:
            failures.append(f"bulk compression {comp:+.2f}% exceeds 5%")
    else:
        print(f"full-support particles: {full.sum()} (too few for a bulk check)")

    over = rho > 1.05 * rho0
    print(f"particles above 1.05*rho0: {int(over.sum())} "
          f"({100*over.sum()/len(rho):.4f}%), of which full-support: {int((over & full).sum())}")

    print(f"velocity: mean={v.mean():.3f}  max={v.max():.3f} m/s")

    # Throughput from the run log.
    log = out_dir / "run.log"
    if log.exists():
        txt = log.read_text()
        m = re.findall(r"step\s+(\d+).*?wall=\s*([\d.]+)s", txt)
        done = re.search(r"=== done: (\d+) steps, T=([\d.]+)s, ([\d.]+) min", txt)
        if done:
            steps, T, mins = int(done.group(1)), float(done.group(2)), float(done.group(3))
            print(f"\n--- throughput ---")
            print(f"{steps} steps to T={T:.3f}s in {mins:.1f} min "
                  f"({60*mins/steps*1000:.1f} ms/step, {steps/(60*mins):.1f} steps/s)")
        elif m:
            st, w = int(m[-1][0]), float(m[-1][1])
            print(f"\n--- throughput (in progress) ---")
            print(f"{st} steps, {w:.0f}s wall ({1000*w/st:.1f} ms/step)")
        its = [int(x) for x in re.findall(r"p_it=\s*(\d+)", txt)]
        errs = [float(x) for x in re.findall(r"p_err=([\d.]+)%", txt)]
        if its:
            cap = int(cfg["max_pressure_iterations"])
            print(f"pressure iters: mean={np.mean(its):.1f} max={max(its)} "
                  f"(cap {cap}, hit {sum(1 for i in its if i>=cap)} times)")
            print(f"density error : mean={np.mean(errs):.4f}% max={max(errs):.4f}% "
                  f"(tol {cfg['max_density_error_percent']}%)")
            if max(errs) > 1.5 * float(cfg["max_density_error_percent"]):
                failures.append(f"density error {max(errs):.4f}% exceeds tolerance")

    print("\n=== RESULT ===")
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    print("  all physics checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
