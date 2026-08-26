"""Overlay several cavity runs' centreline profiles on Ghia, Ghia & Shin (1982).

Same interpolation as plot_cavity_ghia.py, but draws every run on one pair of
axes so boundary-handling variants can be read against each other and against
the reference in a single figure.

    python plot_cavity_ghia_compare.py \
        "Implicit volume map BC, 20k=outputs/cav20k_bender/snapshot_0038587.npz" \
        "Particle BC, 2 layers, 20k=outputs/cav20k_akinci/snapshot_0035560.npz" \
        --particles-per-axis 141 --out outputs/cavity_ghia_compare.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_cavity_ghia import profile

DATA = Path(__file__).parent / "data"
RE_COLUMN = {100: 1, 400: 2, 1000: 3, 3200: 4, 5000: 5, 7500: 6, 10000: 7}
GHIA_LABEL = "Ghia et al, FDM"
SPECTRAL_LABEL = "Botella and Peyret, SEM"
COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", metavar="LABEL=STATE.npz",
                    help="legend label and .npz, e.g. 'Particle BC, 20k=run.npz'")
    ap.add_argument("--reynolds", type=int, default=1000)
    ap.add_argument("--particles-per-axis", type=int, default=141)
    ap.add_argument("--out", type=Path, default=Path("cavity_ghia_compare.png"))
    ap.add_argument("--no-spectral", action="store_true",
                    help="omit the spectral reference curve (Re = 1000 only)")
    args = ap.parse_args()

    support_radius = 2.0 / (args.particles_per_axis + 1)
    column = RE_COLUMN[args.reynolds]
    gu = np.loadtxt(DATA / "ghia1982_u_centreline.txt", comments="#")
    gv = np.loadtxt(DATA / "ghia1982_v_centreline.txt", comments="#")

    spectral = args.reynolds == 1000 and not args.no_spectral
    if spectral:
        su = np.loadtxt(DATA / "spectral_re1000_u_centreline.txt", comments="#")
        sv = np.loadtxt(DATA / "spectral_re1000_v_centreline.txt", comments="#")

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))

    if spectral:
        axes[0].plot(su[:, 1], su[:, 0], "x", ms=6, mew=1.4, color="0.35",
                     ls="none", zorder=6, label=SPECTRAL_LABEL)
        axes[1].plot(sv[:, 0], sv[:, 1], "x", ms=6, mew=1.4, color="0.35",
                     ls="none", zorder=6, label=SPECTRAL_LABEL)

    for index, entry in enumerate(args.runs):
        label, _, path = entry.partition("=")
        if not path:
            raise SystemExit(f"expected LABEL=STATE.npz, got {entry!r}")
        state = np.load(Path(path))
        positions = np.asarray(state["positions"])[:, :2]
        velocities = np.asarray(state["velocities"])[:, :2]

        y_axis, u_profile, _ = profile(
            positions, velocities, support_radius, 1, 0.5)
        x_axis, _, v_profile = profile(
            positions, velocities, support_radius, 0, 0.5)

        rms_u = np.sqrt(np.mean(
            (np.interp(gu[:, 0], y_axis, u_profile) - gu[:, column]) ** 2))
        rms_v = np.sqrt(np.mean(
            (np.interp(gv[:, 0], x_axis, v_profile) - gv[:, column]) ** 2))
        rms = np.sqrt((rms_u ** 2 + rms_v ** 2) / 2)
        if spectral:
            su_rms = np.sqrt(np.mean(
                (np.interp(su[:, 0], y_axis, u_profile) - su[:, 1]) ** 2))
            sv_rms = np.sqrt(np.mean(
                (np.interp(sv[:, 0], x_axis, v_profile) - sv[:, 1]) ** 2))
            spectral_rms = np.sqrt((su_rms ** 2 + sv_rms ** 2) / 2)

        colour = COLOURS[index % len(COLOURS)]
        axes[0].plot(u_profile, y_axis, color=colour, lw=2, label=label)
        axes[1].plot(x_axis, v_profile, color=colour, lw=2, label=label)
        message = f"{label}: vs Ghia  RMS u={rms_u:.4f} v={rms_v:.4f} combined={rms:.4f}"
        if spectral:
            message += (f"   |  vs spectral  RMS u={su_rms:.4f} "
                        f"v={sv_rms:.4f} combined={spectral_rms:.4f}")
        print(message)

    axes[0].plot(gu[:, column], gu[:, 0], "o", ms=6, mfc="none", mew=1.4,
                 color="k", label=GHIA_LABEL, zorder=5)
    axes[1].plot(gv[:, 0], gv[:, column], "o", ms=6, mfc="none", mew=1.4,
                 color="k", label=GHIA_LABEL, zorder=5)

    axes[0].set_xlabel("$u$"), axes[0].set_ylabel("$y$")
    axes[0].set_title("$u$, $x=0.5$")
    axes[1].set_xlabel("$x$"), axes[1].set_ylabel("$v$")
    axes[1].set_title("$v$, $y=0.5$")

    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=9, loc="best")
    figure.suptitle(f"Lid-driven cavity, Re = {args.reynolds}")
    figure.tight_layout()
    figure.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
