"""Plot lid-driven-cavity streamlines from a snapshot, coloured by speed.

Streamlines need a gridded field, so particle velocities are carried onto a
regular grid with the simulation's own SPH interpolation -- the 2-D cubic
kernel at the same support radius -- using Shepard normalisation so that
wall-adjacent nodes, which see a truncated neighbourhood, are not biased low.

    python plot_cavity_streamlines.py outputs/lid_driven_cavity/snapshot_00600.npz

The particle diameter is read from the run's config.json when one sits beside
the snapshot; pass --particle-diameter for a snapshot without one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib


import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

SPEED_RAMP = plt.get_cmap("turbo")


def cubic_kernel_2d(radius: np.ndarray, support_radius: float) -> np.ndarray:
    """SPlisHSPlasH CubicKernel2D, matching the solver's own kernel."""
    q = np.asarray(radius) / support_radius
    normalization = 40.0 / (7.0 * np.pi * support_radius * support_radius)
    values = np.zeros_like(q)
    near, far = q <= 0.5, (q > 0.5) & (q <= 1.0)
    values[near] = normalization * (6.0 * q[near] ** 3 - 6.0 * q[near] ** 2 + 1.0)
    values[far] = normalization * 2.0 * (1.0 - q[far]) ** 3
    return values


def resolve_particle_diameter(snapshot: Path, override: float | None) -> float:
    if override is not None:
        return override
    config_path = snapshot.parent / "config.json"
    if not config_path.exists():
        raise SystemExit(
            f"no config.json beside {snapshot}; pass --particle-diameter"
        )
    return float(json.loads(config_path.read_text())["particle_diameter"])


def interpolate_velocity(
    positions: np.ndarray,
    velocities: np.ndarray,
    support_radius: float,
    grid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(0.0, 1.0, grid)
    grid_x, grid_y = np.meshgrid(axis, axis)
    nodes = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    tree = cKDTree(positions)
    u = np.zeros(len(nodes))
    v = np.zeros(len(nodes))
    for index, neighbours in enumerate(tree.query_ball_point(nodes, support_radius)):
        if not neighbours:
            continue
        offsets = positions[neighbours] - nodes[index]
        weights = cubic_kernel_2d(np.linalg.norm(offsets, axis=1), support_radius)
        total = weights.sum()
        if total <= 0.0:
            continue
        u[index] = weights @ velocities[neighbours, 0] / total
        v[index] = weights @ velocities[neighbours, 1] / total
    return axis, u.reshape(grid, grid), v.reshape(grid, grid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--particle-diameter", type=float)
    parser.add_argument("--grid", type=int, default=250)
    parser.add_argument("--density", type=float, default=5)
    parser.add_argument("--reynolds", default="1000")
    parser.add_argument("--lid-speed", type=float, default=1.0)
    arguments = parser.parse_args()

    diameter = resolve_particle_diameter(arguments.snapshot, arguments.particle_diameter)
    support_radius = 2.0 * diameter

    data = np.load(arguments.snapshot)
    positions = np.asarray(data["positions"])[:, :2]
    velocities = np.asarray(data["velocities"])[:, :2]
    time = float(data["time"])

    axis, u, v = interpolate_velocity(
        positions, velocities, support_radius, arguments.grid
    )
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
    # The lid is the only wall with prescribed motion.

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


    output = arguments.output or arguments.snapshot.with_name(
        f"streamlines_{arguments.snapshot.stem}.png"
    )
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}  (speed max {speed.max():.4f}, t={time:g})")


if __name__ == "__main__":
    main()
