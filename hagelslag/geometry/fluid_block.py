from __future__ import annotations

import jax.numpy as jnp

from ..runtime.config import DamBreakConfig


def _rectilinear_axis_positions(
    min_value: float,
    max_value: float,
    spacing: float,
    count: int | None,
) -> jnp.ndarray:
    extent = float(max_value - min_value)
    radius = 0.5 * spacing
    eps = 1.0e-9
    explicit_count = count is not None

    if count is None:
        count = int(jnp.floor((extent + eps) / spacing))
    if count <= 0:
        return jnp.empty(0, dtype=jnp.asarray(0.0).dtype)

    if explicit_count:
        required_extent = (count + 1) * spacing
        if required_extent > extent + eps:
            msg = (
                f"Seed extent {extent:.6f} is too small for {count} particles of spacing {spacing:.6f}; "
                f"need at least {required_extent:.6f}."
            )
            raise ValueError(msg)
        return min_value + spacing + jnp.arange(count) * spacing

    required_extent = count * spacing
    clearance = 0.5 * (extent - required_extent)
    first_center = min_value + clearance + radius
    return first_center + jnp.arange(count) * spacing


def make_grid_points(min_corner: jnp.ndarray, max_corner: jnp.ndarray, spacing: float) -> jnp.ndarray:
    min_corner = jnp.asarray(min_corner)
    max_corner = jnp.asarray(max_corner)
    axes = [
        min_corner[k] + spacing * jnp.arange(int(jnp.floor((max_corner[k] - min_corner[k]) / spacing)) + 1)
        for k in range(3)
    ]
    xx, yy, zz = jnp.meshgrid(*axes, indexing="ij")
    return jnp.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)), axis=1)


def make_fluid_block(config: DamBreakConfig) -> jnp.ndarray:
    particle_radius = config.particle_radius
    diam = config.particle_diameter
    mode = config.fluid_block_mode
    eps = 1.0e-9
    min_x = tuple(float(v) for v in config.fluid_min)
    max_x = tuple(float(v) for v in config.fluid_max)

    if mode == 0:
        counts = config.fluid_counts
        spacing = config.spacing_vec
        axes = [
            _rectilinear_axis_positions(min_x[k], max_x[k], spacing[k], None if counts is None else counts[k])
            for k in range(2)
        ]
        axes.append(
            jnp.asarray([0.0], dtype=axes[0].dtype)
            if config.sim2d
            else _rectilinear_axis_positions(min_x[2], max_x[2], spacing[2], None if counts is None else counts[2])
        )
        if any(axis.size == 0 for axis in axes):
            return jnp.empty((0, 3), dtype=jnp.asarray(0.0).dtype)
        xx, yy, zz = jnp.meshgrid(*axes, indexing="ij")
        return jnp.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)), axis=1)

    xshift = diam
    yshift = diam
    if mode == 1:
        yshift = float(3.0**0.5) * particle_radius + eps
    elif mode == 2:
        xshift = float(6.0**0.5) * diam / 3.0 + eps
        yshift = float(3.0**0.5) * particle_radius + eps

    diff = [max_x[k] - min_x[k] for k in range(3)]
    if mode == 1:
        diff[0] -= diam
        diff[2] -= diam
    elif mode == 2:
        diff[0] -= xshift
        diff[2] -= diam

    steps_x = round(diff[0] / xshift) - 1
    steps_y = round(diff[1] / yshift) - 1
    steps_z = round(diff[2] / diam) - 1
    if steps_x <= 1 or steps_y <= 1 or steps_z <= 1:
        return jnp.empty((0, 3), dtype=jnp.asarray(0.0).dtype)

    start = (min_x[0] + diam, min_x[1] + diam, min_x[2] + diam)
    points: list[tuple[float, float, float]] = []
    for j in range(steps_x):
        for k in range(steps_y):
            for l in range(steps_z):
                curr = [j * xshift + start[0], k * yshift + start[1], l * diam + start[2]]
                if mode == 1:
                    if k % 2 == 0:
                        curr[2] += particle_radius
                    else:
                        curr[0] += particle_radius
                elif mode == 2:
                    curr[2] += particle_radius
                    if j % 2:
                        curr[2] += diam / (2.0 * (-1.0 if k % 2 else 1.0))
                    if k % 2 == 0:
                        curr[0] += xshift / 2.0
                points.append((curr[0], curr[1], curr[2]))
    return jnp.asarray(points)
