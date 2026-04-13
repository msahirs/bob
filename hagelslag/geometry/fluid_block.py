from __future__ import annotations

import numpy as np

from ..runtime.config import DamBreakConfig


def _rectilinear_axis_positions(
    min_value: float,
    max_value: float,
    diameter: float,
    count: int | None,
) -> np.ndarray:
    extent = float(max_value - min_value)
    radius = 0.5 * diameter
    eps = 1.0e-9
    explicit_count = count is not None

    if count is None:
        count = int(np.floor((extent + eps) / diameter))
    if count <= 0:
        return np.empty(0, dtype=np.float64)

    # Match the regular block seeding used by SPlisHSPlasH:
    # the first center is at min + d and the box extent required for n particles
    # is (n + 1) * d. This leaves one particle radius of free space to the seed
    # primitive on both sides and avoids a compressed wall-touching initial state.
    if explicit_count:
        required_extent = (count + 1) * diameter
        if required_extent > extent + eps:
            raise ValueError(
                f"Seed extent {extent:.6f} is too small for {count} particles of diameter {diameter:.6f} "
                f"with SPlisHSPlasH-style regular seeding; need at least {(count + 1) * diameter:.6f}."
            )
        return min_value + diameter + np.arange(count, dtype=np.float64) * diameter

    required_extent = count * diameter
    clearance = 0.5 * (extent - required_extent)
    first_center = min_value + clearance + radius
    return first_center + np.arange(count, dtype=np.float64) * diameter


def make_grid_points(min_corner: np.ndarray, max_corner: np.ndarray, spacing: float) -> np.ndarray:
    axes = [
        np.arange(min_corner[k], max_corner[k] + 0.25 * spacing, spacing, dtype=np.float64)
        for k in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def make_fluid_block(config: DamBreakConfig) -> np.ndarray:
    particle_radius = config.particle_radius
    diam = config.particle_diameter
    mode = config.fluid_block_mode
    eps = 1.0e-9
    min_x = np.asarray(config.fluid_min, dtype=np.float64)
    max_x = np.asarray(config.fluid_max, dtype=np.float64)

    if mode == 0:
        counts = config.fluid_counts
        axes = [
            _rectilinear_axis_positions(min_x[k], max_x[k], diam, None if counts is None else counts[k])
            for k in range(3)
        ]
        if any(axis.size == 0 for axis in axes):
            return np.empty((0, 3), dtype=np.float64)
        xx, yy, zz = np.meshgrid(*axes, indexing="ij")
        return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    xshift = diam
    yshift = diam
    if mode == 1:
        yshift = np.sqrt(3.0) * particle_radius + eps
    elif mode == 2:
        xshift = np.sqrt(6.0) * diam / 3.0 + eps
        yshift = np.sqrt(3.0) * particle_radius + eps

    diff = max_x - min_x
    if mode == 1:
        diff[0] -= diam
        diff[2] -= diam
    elif mode == 2:
        diff[0] -= xshift
        diff[2] -= diam

    steps_x = int(round(diff[0] / xshift)) - 1
    steps_y = int(round(diff[1] / yshift)) - 1
    steps_z = int(round(diff[2] / diam)) - 1
    if steps_x <= 1 or steps_y <= 1 or steps_z <= 1:
        return np.empty((0, 3), dtype=np.float64)

    start = min_x + diam * np.ones(3, dtype=np.float64)
    pts: list[np.ndarray] = []
    for j in range(steps_x):
        for k in range(steps_y):
            for l in range(steps_z):
                curr = np.array([j * xshift, k * yshift, l * diam], dtype=np.float64) + start
                if mode == 1:
                    if k % 2 == 0:
                        curr += np.array([0.0, 0.0, particle_radius], dtype=np.float64)
                    else:
                        curr += np.array([particle_radius, 0.0, 0.0], dtype=np.float64)
                elif mode == 2:
                    curr += np.array([0.0, 0.0, particle_radius], dtype=np.float64)
                    shift_vec = np.zeros(3, dtype=np.float64)
                    if j % 2:
                        shift_vec[2] += diam / (2.0 * (-1.0 if k % 2 else 1.0))
                    if k % 2 == 0:
                        shift_vec[0] += xshift / 2.0
                    curr += shift_vec
                pts.append(curr)
    return np.asarray(pts, dtype=np.float64)
