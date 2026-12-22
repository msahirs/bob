"""Plot a cavity run's centreline profiles against Ghia, Ghia & Shin (1982).

Takes one snapshot of a run and draws u along the vertical centre line and v
along the horizontal one, with the reference tabulated values overlaid.

The particle diameter is read from the run's config.json when one sits beside
the snapshot; pass --particle-diameter for a snapshot without one.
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
from plot_cavity_streamlines import resolve_particle_diameter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path, help="snapshot_*.npz of a cavity run")
    ap.add_argument("--reynolds", type=int, default=1000)
    ap.add_argument("--particle-diameter", type=float)
    ap.add_argument("--out", type=Path, default=Path("cavity_ghia.png"))
    args = ap.parse_args()

    state = np.load(args.state)
    positions = np.asarray(state["positions"])[:, :2]
    velocities = np.asarray(state["velocities"])[:, :2]
    support_radius = 2.0 * resolve_particle_diameter(
        args.state, args.particle_diameter)

    ghia_u = ghia_profile("u", args.reynolds)
    ghia_v = ghia_profile("v", args.reynolds)
    line, u_profile, v_profile = centreline_profiles(
        positions, velocities, support_radius)
    rms_u = rms_error(ghia_u, line, u_profile)
    rms_v = rms_error(ghia_v, line, v_profile)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].plot(u_profile, line, color="#1f77b4", lw=2, label="hagelslag")
    axes[0].plot(ghia_u[1], ghia_u[0], "o", ms=5, mfc="none",
                 color="k", label="Ghia et al. 1982")
    axes[0].set_xlabel("u"), axes[0].set_ylabel("y")
    axes[0].set_title(f"u on x = 0.5   (RMS {rms_u:.4f})")

    axes[1].plot(line, v_profile, color="#d62728", lw=2, label="hagelslag")
    axes[1].plot(ghia_v[0], ghia_v[1], "o", ms=5, mfc="none",
                 color="k", label="Ghia et al. 1982")
    axes[1].set_xlabel("x"), axes[1].set_ylabel("v")
    axes[1].set_title(f"v on y = 0.5   (RMS {rms_v:.4f})")

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(frameon=False)
    figure.suptitle(f"Lid-driven cavity, Re = {args.reynolds}")
    figure.tight_layout()
    figure.savefig(args.out, dpi=140)
    print(f"{args.out}  RMS u={rms_u:.4f} v={rms_v:.4f} "
          f"combined={combined_rms(rms_u, rms_v):.4f}")


if __name__ == "__main__":
    main()
