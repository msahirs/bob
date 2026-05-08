from __future__ import annotations

from functools import partial
from math import floor

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig


@partial(jax.jit, static_argnames=("min_value", "max_value", "spacing"))
def _axis_points(min_value: float, max_value: float, spacing: float) -> jnp.ndarray:
    count = floor((max_value - min_value) / spacing) + 1
    return min_value + spacing * jnp.arange(max(count, 1), dtype=jnp.float32)


@partial(jax.jit, static_argnames=("constant_axis", "constant_value"))
def _face_points(
    constant_axis: int,
    constant_value: float,
    axes: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
) -> jnp.ndarray:
    varying = [axis for axis in range(3) if axis != constant_axis]
    a, b = jnp.meshgrid(axes[varying[0]], axes[varying[1]], indexing="ij")
    points = jnp.zeros((a.size, 3), dtype=jnp.float32)
    points = points.at[:, constant_axis].set(jnp.asarray(constant_value, dtype=jnp.float32))
    points = points.at[:, varying[0]].set(a.reshape(-1))
    points = points.at[:, varying[1]].set(b.reshape(-1))
    return points


def make_boundary_shell(config: DamBreakConfig) -> jnp.ndarray:
    domain_min = tuple(float(v) for v in config.domain_min)
    domain_max = tuple(float(v) for v in config.domain_max)
    spacing = float(config.boundary_spacing)
    axes = tuple(_axis_points(domain_min[k], domain_max[k], spacing) for k in range(3))
    faces = []
    for axis in range(3):
        faces.append(_face_points(axis, domain_min[axis], axes))
        faces.append(_face_points(axis, domain_max[axis], axes))
    return jnp.unique(jnp.concatenate(faces, axis=0), axis=0)
