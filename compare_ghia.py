"""Compare lid-driven-cavity runs against Ghia, Ghia & Shin (1982).

The reference is Tables I and II of that paper (u along the vertical centre
line, v along the horizontal centre line), digitised in data/ghia1982_*.txt.

Particle velocities are carried onto the centre lines by the solver's own SPH
interpolation, and averaged over a trailing time window so the comparison is
against a steady state rather than one instant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cavity_reference import (
    centreline_profiles,
    combined_rms,
    ghia_profile,
    rms_error,
)
from hagelslag.rendering import snapshot_paths
from plot_cavity_streamlines import resolve_particle_diameter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, nargs="+")
    ap.add_argument("--label", nargs="+")
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--reynolds", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=201)
    ap.add_argument("--output", type=Path, default=Path("outputs/ghia_comparison.png"))
    a = ap.parse_args()

    gy, gu = ghia_profile("u", a.reynolds)
    gx, gv = ghia_profile("v", a.reynolds)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=170)
    colours = ["#1c4f80", "#c1553a", "#3f8f5b"]
    report = []

    for k, run in enumerate(a.run_dir):
        label = a.label[k] if a.label and k < len(a.label) else run.name
        files = snapshot_paths(run)
        h = 2.0 * resolve_particle_diameter(files[0], None)
        times = np.array([float(np.load(f)["time"]) for f in files])
        keep = times >= times[-1] - a.window
        window = [f for f, m in zip(files, keep) if m]

        uu = np.zeros(a.samples); vv = np.zeros(a.samples)
        for f in window:
            d = np.load(f)
            axis, u1, v1 = centreline_profiles(
                np.asarray(d["positions"])[:, :2],
                np.asarray(d["velocities"])[:, :2], h, a.samples)
            uu += u1; vv += v1
        uu /= len(window); vv /= len(window)

        rms_u = rms_error((gy, gu), axis, uu)
        rms_v = rms_error((gx, gv), axis, vv)
        report.append((label, len(window), times[keep][0], times[-1],
                       rms_u, rms_v, combined_rms(rms_u, rms_v),
                       uu.min(), axis[uu.argmin()], vv.min(), axis[vv.argmin()],
                       vv.max(), axis[vv.argmax()]))

        axes[0].plot(uu, axis, color=colours[k % 3], lw=1.6, label=label)
        axes[1].plot(axis, vv, color=colours[k % 3], lw=1.6, label=label)

    axes[0].plot(gu, gy, "o", ms=4.5, mfc="none", mec="black", mew=1.1,
                 label=f"Ghia et al. 1982 (Re={a.reynolds})")
    axes[1].plot(gx, gv, "o", ms=4.5, mfc="none", mec="black", mew=1.1,
                 label=f"Ghia et al. 1982 (Re={a.reynolds})")
    axes[0].set_xlabel("u / U"); axes[0].set_ylabel("y / L")
    axes[0].set_title("u along vertical centre line (x = 0.5)", fontsize=10)
    axes[1].set_xlabel("x / L"); axes[1].set_ylabel("v / U")
    axes[1].set_title("v along horizontal centre line (y = 0.5)", fontsize=10)
    for ax in axes:
        ax.axhline(0, color="#c9ced3", lw=0.8, zorder=0)
        ax.axvline(0, color="#c9ced3", lw=0.8, zorder=0)
        ax.legend(fontsize=8.5, frameon=False)
        ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, bbox_inches="tight", facecolor="white")

    print(f"{'run':<16}{'frames':>7}{'window':>16}{'RMS u':>9}{'RMS v':>9}{'RMS all':>9}")
    for r in report:
        print(f"{r[0]:<16}{r[1]:>7d}{f'{r[2]:.1f}-{r[3]:.1f}':>16}"
              f"{r[4]:>9.4f}{r[5]:>9.4f}{r[6]:>9.4f}")
    print(f"\n{'run':<16}{'u_min':>9}{'at y':>7}{'v_min':>9}{'at x':>7}{'v_max':>9}{'at x':>7}")
    for r in report:
        print(f"{r[0]:<16}{r[7]:>9.4f}{r[8]:>7.3f}{r[9]:>9.4f}{r[10]:>7.3f}"
              f"{r[11]:>9.4f}{r[12]:>7.3f}")
    print(f"{'Ghia 1982':<16}{gu.min():>9.4f}{gy[gu.argmin()]:>7.3f}"
          f"{gv.min():>9.4f}{gx[gv.argmin()]:>7.3f}{gv.max():>9.4f}{gx[gv.argmax()]:>7.3f}")
    print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
