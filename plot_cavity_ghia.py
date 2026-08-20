"""Plot a cavity run's centreline profiles against Ghia, Ghia & Shin (1982).

Takes the .npz written by the cavity probe (positions/velocities/densities of
the final state) and draws u along the vertical centre line and v along the
horizontal one, with the reference tabulated values overlaid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_cavity_streamlines import cubic_kernel_2d

DATA = Path(__file__).parent / "data"
RE_COLUMN = {100: 1, 400: 2, 1000: 3, 3200: 4, 5000: 5, 7500: 6, 10000: 7}


def profile(positions, velocities, support_radius, along, fixed, samples=201):
    """Shepard-normalised SPH interpolation onto a centre line."""
    axis = np.linspace(0.0, 1.0, samples)
    u = np.zeros(samples)
    v = np.zeros(samples)
    for i, a in enumerate(axis):
        node = np.array([a, fixed] if along == 0 else [fixed, a])
        radius = np.hypot(*(positions - node).T)
        near = radius < support_radius
        if not near.any():
            continue
        w = cubic_kernel_2d(radius[near], support_radius)
        total = w.sum()
        if total <= 0:
            continue
        u[i] = w @ velocities[near, 0] / total
        v[i] = w @ velocities[near, 1] / total
    return axis, u, v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path, help=".npz written by the cavity probe")
    ap.add_argument("--reynolds", type=int, default=1000)
    ap.add_argument("--particles-per-axis", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("cavity_ghia.png"))
    args = ap.parse_args()

    state = np.load(args.state)
    positions = np.asarray(state["positions"])[:, :2]
    velocities = np.asarray(state["velocities"])[:, :2]
    support_radius = 2.0 / (args.particles_per_axis + 1)

    column = RE_COLUMN[args.reynolds]
    gu = np.loadtxt(DATA / "ghia1982_u_centreline.txt", comments="#")
    gv = np.loadtxt(DATA / "ghia1982_v_centreline.txt", comments="#")

    y_axis, u_profile, _ = profile(positions, velocities, support_radius, 1, 0.5)
    x_axis, _, v_profile = profile(positions, velocities, support_radius, 0, 0.5)

    rms_u = np.sqrt(np.mean(
        (np.interp(gu[:, 0], y_axis, u_profile) - gu[:, column]) ** 2))
    rms_v = np.sqrt(np.mean(
        (np.interp(gv[:, 0], x_axis, v_profile) - gv[:, column]) ** 2))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].plot(u_profile, y_axis, color="#1f77b4", lw=2, label="hagelslag")
    axes[0].plot(gu[:, column], gu[:, 0], "o", ms=5, mfc="none",
                 color="k", label="Ghia et al. 1982")
    axes[0].set_xlabel("u"), axes[0].set_ylabel("y")
    axes[0].set_title(f"u on x = 0.5   (RMS {rms_u:.4f})")

    axes[1].plot(x_axis, v_profile, color="#d62728", lw=2, label="hagelslag")
    axes[1].plot(gv[:, 0], gv[:, column], "o", ms=5, mfc="none",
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
          f"combined={np.sqrt((rms_u**2 + rms_v**2) / 2):.4f}")


if __name__ == "__main__":
    main()
