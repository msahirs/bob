"""Compare a lid-driven-cavity run against Ghia, Ghia & Shin (1982), Re=1000.

The reference is Tables I and II of that paper (u along the vertical centre
line, v along the horizontal centre line), digitised in data/ghia1982_*.txt.

Particle velocities are carried onto the centre lines by the solver's own SPH
interpolation, and averaged over a trailing time window so the comparison is
against a steady state rather than one instant.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_cavity_streamlines import cubic_kernel_2d

DATA = Path(__file__).parent / "data"
RE_COLUMN = {100: 1, 400: 2, 1000: 3, 3200: 4, 5000: 5, 7500: 6, 10000: 7}


def ghia(kind: str, reynolds: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.loadtxt(DATA / f"ghia1982_{kind}_centreline.txt", comments="#")
    order = np.argsort(rows[:, 0])
    return rows[order, 0], rows[order, RE_COLUMN[reynolds]]


def line_profile(positions, velocities, support_radius, along, fixed, samples):
    """Shepard-normalised SPH interpolation onto a centre line."""
    axis = np.linspace(0.0, 1.0, samples)
    nodes = np.zeros((samples, 2))
    nodes[:, along] = axis
    nodes[:, 1 - along] = fixed
    u = np.zeros(samples)
    v = np.zeros(samples)
    for i, node in enumerate(nodes):
        offset = positions - node
        radius = np.hypot(offset[:, 0], offset[:, 1])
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
    ap.add_argument("run_dir", type=Path, nargs="+")
    ap.add_argument("--label", nargs="+")
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--reynolds", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=201)
    ap.add_argument("--output", type=Path, default=Path("outputs/ghia_comparison.png"))
    a = ap.parse_args()

    gy, gu = ghia("u", a.reynolds)
    gx, gv = ghia("v", a.reynolds)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=170)
    colours = ["#1c4f80", "#c1553a", "#3f8f5b"]
    report = []

    for k, run in enumerate(a.run_dir):
        label = a.label[k] if a.label and k < len(a.label) else run.name
        cfg = json.loads((run / "config.json").read_text())
        h = 2.0 * float(cfg["particle_diameter"])
        files = sorted(glob.glob(str(run / "snapshot_*.npz")),
                       key=lambda p: int(Path(p).stem.split("_")[-1]))
        times = np.array([float(np.load(f)["time"]) for f in files])
        keep = times >= times[-1] - a.window
        window = [f for f, m in zip(files, keep) if m]

        uu = np.zeros(a.samples); vv = np.zeros(a.samples)
        for f in window:
            d = np.load(f)
            p = np.asarray(d["positions"])[:, :2]
            v = np.asarray(d["velocities"])[:, :2]
            _, u1, _ = line_profile(p, v, h, 1, 0.5, a.samples)   # u(y) at x=0.5
            _, _, v1 = line_profile(p, v, h, 0, 0.5, a.samples)   # v(x) at y=0.5
            uu += u1; vv += v1
        uu /= len(window); vv /= len(window)
        axis = np.linspace(0.0, 1.0, a.samples)

        eu = np.interp(gy, axis, uu) - gu
        ev = np.interp(gx, axis, vv) - gv
        rms = np.sqrt((np.r_[eu, ev] ** 2).mean())
        report.append((label, len(window), times[keep][0], times[-1],
                       np.sqrt((eu**2).mean()), np.sqrt((ev**2).mean()), rms,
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
