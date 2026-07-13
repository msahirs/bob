from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from .volume_map import BoxVolumeMap, _legendre_gauss


class VolumeMapData(Protocol):
    box_min: jax.Array
    box_max: jax.Array
    support_radius: float
    particle_radius: float
    map_thickness: float
    solid_inside: bool
    closed_faces: tuple[bool, bool, bool, bool, bool, bool]
    m_map: Any
    m_signed_distance_field_id: int
    m_boundary_volume_field_id: int

    def clone_with_fresh_query_buffers(self) -> "VolumeMapData": ...


@runtime_checkable
class RigidGeometry(Protocol):
    """Geometry contract consumed by the rigid-fluid backend.

    Implementations provide a Bender volume map, full-surface quadrature, and
    body-frame mass properties. The solver itself has no primitive-specific
    branches.
    """

    def volume_map(
        self,
        *,
        support_radius: float,
        particle_radius: float,
        map_resolution: jax.Array,
        map_thickness: float,
        cache_dir: str | None,
    ) -> VolumeMapData: ...

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def mass_properties(self, density: float, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...


@dataclass(frozen=True, slots=True)
class BoxGeometry:
    """Axis-aligned box primitive in its body frame."""

    size: tuple[float, float, float]
    quadrature_order: int = 8

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        size = jnp.asarray(self.size, dtype=dtype)
        return -0.5 * size, 0.5 * size

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        half = tuple(0.5 * float(value) for value in self.size)
        return tuple(-value for value in half), half

    def volume_map(
        self,
        *,
        support_radius: float,
        particle_radius: float,
        map_resolution: jax.Array,
        map_thickness: float,
        cache_dir: str | None,
    ) -> BoxVolumeMap:
        lo, hi = self.local_bounds(jnp.asarray(0.0).dtype)
        return BoxVolumeMap(
            box_min=lo,
            box_max=hi,
            support_radius=support_radius,
            particle_radius=particle_radius,
            map_resolution=map_resolution,
            map_thickness=map_thickness,
            solid_inside=True,
            cache_dir=cache_dir,
        )

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        lo, hi = self.local_bounds(dtype)
        nodes, line_weights = _legendre_gauss(self.quadrature_order, dtype)
        u = 0.5 * (nodes + 1.0)
        a, b = jnp.meshgrid(u, u, indexing="ij")
        wa, wb = jnp.meshgrid(line_weights, line_weights, indexing="ij")
        uv = jnp.stack((a.reshape(-1), b.reshape(-1)), axis=1)
        unit_weights = 0.25 * (wa * wb).reshape(-1)
        points: list[jax.Array] = []
        weights: list[jax.Array] = []
        for axis in range(3):
            other = tuple(i for i in range(3) if i != axis)
            area = (hi[other[0]] - lo[other[0]]) * (hi[other[1]] - lo[other[1]])
            for side in range(2):
                face = jnp.broadcast_to(0.5 * (lo + hi), (uv.shape[0], 3))
                face = face.at[:, axis].set((lo if side == 0 else hi)[axis])
                face = face.at[:, other[0]].set(lo[other[0]] + uv[:, 0] * (hi[other[0]] - lo[other[0]]))
                face = face.at[:, other[1]].set(lo[other[1]] + uv[:, 1] * (hi[other[1]] - lo[other[1]]))
                points.append(face)
                weights.append(area * unit_weights)
        return jnp.concatenate(points, axis=0), jnp.concatenate(weights, axis=0)

    def mass_properties(self, density: float, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        size = jnp.asarray(self.size, dtype=dtype)
        mass = jnp.asarray(density, dtype=dtype) * jnp.prod(size)
        sx, sy, sz = size
        inertia = (mass / 12.0) * jnp.asarray(
            (sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy), dtype=dtype
        )
        return mass, jnp.diag(1.0 / inertia)


@dataclass(frozen=True, slots=True)
class SampledVolumeGeometry:
    """General geometry supplied through backend-native data.

    This is the extension point for imported meshes or procedural shapes: the
    caller supplies the volume map used by fluid coupling, surface quadrature,
    volume, and the body-frame inertia tensor per unit density.
    """

    map: VolumeMapData
    surface_points: jax.Array
    surface_weights: jax.Array
    volume: float
    inertia_per_density: jax.Array

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.map.box_min, dtype=dtype), jnp.asarray(self.map.box_max, dtype=dtype)

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            tuple(float(value) for value in self.map.box_min.tolist()),
            tuple(float(value) for value in self.map.box_max.tolist()),
        )

    def volume_map(self, **_: object) -> VolumeMapData:
        return self.map.clone_with_fresh_query_buffers()

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.surface_points, dtype=dtype), jnp.asarray(self.surface_weights, dtype=dtype)

    def mass_properties(self, density: float, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        mass = jnp.asarray(density * self.volume, dtype=dtype)
        inertia = jnp.asarray(density, dtype=dtype) * jnp.asarray(self.inertia_per_density, dtype=dtype)
        return mass, jnp.linalg.inv(inertia)


@dataclass(frozen=True, slots=True)
class RigidBodyDefinition:
    geometry: RigidGeometry
    center: tuple[float, float, float]
    density: float
    rotation: tuple[tuple[float, float, float], ...] | None = None
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
