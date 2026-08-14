"""Plot the time-averaged cavity velocity field over a trailing time window.

Particles move, so the average has to be Eulerian: every snapshot in the window
is carried onto the same fixed grid by the solver's own SPH interpolation, and
the grid fields are averaged. Averaging particle velocities directly would mix
different locations.

    python plot_cavity_time_average.py outputs/lid_driven_cavity_re1000_25k --window 100

Streamlines trace the mean field and are coloured by |<u>| -- the magnitude of
the mean velocity, not the mean of the magnitudes.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_cavity_streamlines import (
    SPEED_RAMP,
    interpolate_velocity,
    resolve_particle_diameter,
)

_WORKER: dict = {}


def _configure(support_radius: float, grid: int) -> None:
    _WORKER["support_radius"] = support_radius
    _WORKER["grid"] = grid


def _partial_sum(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Sum the fields of a chunk of snapshots inside the worker.

    Returning one grid per chunk rather than per snapshot: shipping every
    snapshot's field back costs more in pickling and page faults than the
    interpolation itself.
    """
    grid = _WORKER["grid"]
    total_u = np.zeros((grid, grid))
    total_v = np.zeros((grid, grid))
    for path in paths:
        data = np.load(path)
        _, u, v = interpolate_velocity(
            np.asarray(data["positions"])[:, :2],
            np.asarray(data["velocities"])[:, :2],
            _WORKER["support_radius"],
            grid,
        )
        total_u += u
        total_v += v
    return total_u, total_v


def snapshot_time(path: Path) -> float:
    """npz members decompress lazily, so this reads only the time array."""
    return float(np.load(path)["time"])


def window_start(snapshots: list[Path], target: float) -> int:
    """First index whose time >= target, by bisection.

    Time is monotonic in step, so this touches O(log n) files instead of
    opening every snapshot in the directory just to find the window.
    """
    low, high = 0, len(snapshots) - 1
    while low < high:
        middle = (low + high) // 2
        if snapshot_time(snapshots[middle]) < target:
            low = middle + 1
        else:
            high = middle
    return low


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_dir", type=Path)
    parser.add_argument("--window", type=float, default=100.0,
                        help="trailing time window to average over")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--particle-diameter", type=float)
    parser.add_argument("--grid", type=int, default=250)
    parser.add_argument("--density", type=float, default=5)
    parser.add_argument("--stride", type=int, default=1,
                        help="use every Nth snapshot in the window")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="snapshots interpolated in parallel (1 = serial)")
    arguments = parser.parse_args()

    snapshots = sorted(
        arguments.snapshot_dir.glob("snapshot_*.npz"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not snapshots:
        raise SystemExit(f"no snapshots in {arguments.snapshot_dir}")

    end = snapshot_time(snapshots[-1])
    first = window_start(snapshots, end - arguments.window)
    selected = snapshots[first:][:: arguments.stride]
    if len(selected) < 2:
        raise SystemExit("window contains fewer than two snapshots")
    start = snapshot_time(selected[0])

    diameter = resolve_particle_diameter(selected[0], arguments.particle_diameter)
    support_radius = 2.0 * diameter

    axis = np.linspace(0.0, 1.0, arguments.grid)
    print(f"averaging {len(selected)} snapshots over t = {start:g} .. {end:g}"
          f"  ({arguments.workers} workers)")

    mean_u = np.zeros((arguments.grid, arguments.grid))
    mean_v = np.zeros((arguments.grid, arguments.grid))
    if arguments.workers > 1:
        chunks = [list(chunk) for chunk in np.array_split(selected, arguments.workers)
                  if len(chunk)]
        with ProcessPoolExecutor(
            max_workers=arguments.workers,
            initializer=_configure,
            initargs=(support_radius, arguments.grid),
        ) as pool:
            for u, v in pool.map(_partial_sum, chunks):
                mean_u += u
                mean_v += v
    else:
        _configure(support_radius, arguments.grid)
        u, v = _partial_sum(selected)
        mean_u += u
        mean_v += v
    mean_u /= len(selected)
    mean_v /= len(selected)

    u, v = mean_u, mean_v
    speed = np.hypot(u, v)

    figure, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    figure.patch.set_facecolor("white")
    ax.set_facecolor("white")

    stream = ax.streamplot(
        axis, axis, u, v,
        color=speed, cmap=SPEED_RAMP, norm=plt.Normalize(0.0, speed.max()),
        density=arguments.density, linewidth=1.0, arrowsize=0.75,
    )

    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1.0))

    bar = figure.colorbar(stream.lines, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("|u| / U", fontsize=9.5)
    bar.ax.tick_params(labelsize=8.5, length=3)
    bar.outline.set_edgecolor("#d6dbe0")

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("x / L", fontsize=9.5)
    ax.set_ylabel("y / L", fontsize=9.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=8.5, length=3)

    output = arguments.output or arguments.snapshot_dir / (
        f"streamlines_mean_t{start:g}-{end:g}.png"
    )
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}  (mean speed max {speed.max():.4f})")


if __name__ == "__main__":
    main()
