from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from .volume_map import BoxVolumeMap, _legendre_gauss, box_signed_distance_and_normal


_BOX_VOLUME_MAP_CACHE: dict[tuple[object, ...], BoxVolumeMap] = {}
_BOX_SURFACE_CACHE: dict[tuple[object, ...], tuple[jax.Array, jax.Array]] = {}
_BOX_WITNESS_CACHE: dict[tuple[object, ...], jax.Array] = {}


@dataclass(frozen=True, slots=True)
class NativeContactGeometryData:
    """Immutable data for one native signed-distance contact geometry."""

    kind: int
    map_domain_min: jax.Array
    map_domain_max: jax.Array
    map_resolution: jax.Array
    map_cell_size: jax.Array
    map_inv_cell_size: jax.Array
    map_cells: jax.Array
    signed_distance_nodes: jax.Array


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

    def signed_distance_and_normal(self, x: jax.Array) -> tuple[jax.Array, jax.Array]: ...

    def native_contact_data(self, dtype: jnp.dtype) -> NativeContactGeometryData: ...

    def contact_query_key(self) -> tuple[object, ...]: ...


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
        sim2d: bool = False,
        cache_dir: str | None = None,
    ) -> VolumeMapData: ...

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def contact_witness_points(self, dtype: jnp.dtype) -> jax.Array: ...

    def mass_properties(self, density: float, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]: ...

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]: ...

    def signed_distance_and_normal(self, x: jax.Array) -> tuple[jax.Array, jax.Array]: ...


@dataclass(frozen=True, slots=True)
class BoxGeometry:
    """Axis-aligned box primitive in its body frame."""

    size: tuple[float, float, float]
    quadrature_order: int = 8

    def contact_query_key(self) -> tuple[object, ...]:
        return (BoxGeometry, tuple(float(value) for value in self.size))

    def native_contact_data(self, dtype: jnp.dtype) -> NativeContactGeometryData:
        empty_real = jnp.empty((0,), dtype=dtype)
        empty_int = jnp.empty((0,), dtype=jnp.int32)
        return NativeContactGeometryData(
            kind=0,
            map_domain_min=jnp.zeros((3,), dtype=dtype),
            map_domain_max=jnp.zeros((3,), dtype=dtype),
            map_resolution=jnp.zeros((3,), dtype=jnp.int32),
            map_cell_size=jnp.zeros((3,), dtype=dtype),
            map_inv_cell_size=jnp.zeros((3,), dtype=dtype),
            map_cells=empty_int.reshape((0, 32)),
            signed_distance_nodes=empty_real,
        )

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        size = jnp.asarray(self.size, dtype=dtype)
        return -0.5 * size, 0.5 * size

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        half = tuple(0.5 * float(value) for value in self.size)
        return tuple(-value for value in half), half

    def signed_distance_and_normal(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Positive distance outside the solid and its outward normal."""
        lo, hi = self.local_bounds(x.dtype)
        inside_positive_distance, inward_normal = box_signed_distance_and_normal(x, lo, hi, 0.0)
        return -inside_positive_distance, -inward_normal

    def volume_map(
        self,
        *,
        support_radius: float,
        particle_radius: float,
        map_resolution: jax.Array,
        map_thickness: float,
        sim2d: bool = False,
        cache_dir: str | None = None,
    ) -> BoxVolumeMap:
        lo, hi = self.local_bounds(jnp.asarray(0.0).dtype)
        key = (
            tuple(float(value) for value in self.size),
            str(lo.dtype),
            float(support_radius),
            float(particle_radius),
            tuple(int(value) for value in jnp.asarray(map_resolution).tolist()),
            float(map_thickness),
            bool(sim2d),
            cache_dir,
        )
        volume_map = _BOX_VOLUME_MAP_CACHE.get(key)
        if volume_map is None:
            volume_map = BoxVolumeMap(
                box_min=lo,
                box_max=hi,
                support_radius=support_radius,
                particle_radius=particle_radius,
                map_resolution=map_resolution,
                map_thickness=map_thickness,
                sim2d=sim2d,
                solid_inside=True,
                cache_dir=cache_dir,
            )
            _BOX_VOLUME_MAP_CACHE[key] = volume_map
        return volume_map.clone_with_fresh_query_buffers()

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        key = (tuple(float(value) for value in self.size), int(self.quadrature_order), str(jnp.dtype(dtype)))
        cached = _BOX_SURFACE_CACHE.get(key)
        if cached is not None:
            return cached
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
        result = jnp.concatenate(points, axis=0), jnp.concatenate(weights, axis=0)
        _BOX_SURFACE_CACHE[key] = result
        return result

    def contact_witness_points(self, dtype: jnp.dtype) -> jax.Array:
        key = (tuple(float(value) for value in self.size), str(jnp.dtype(dtype)))
        cached = _BOX_WITNESS_CACHE.get(key)
        if cached is not None:
            return cached
        lo, hi = self.local_bounds(dtype)
        result = jnp.asarray(
            tuple((x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])),
            dtype=dtype,
        )
        _BOX_WITNESS_CACHE[key] = result
        return result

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

    def contact_query_key(self) -> tuple[object, ...]:
        return (SampledVolumeGeometry, id(self.map))

    def native_contact_data(self, dtype: jnp.dtype) -> NativeContactGeometryData:
        grid = self.map.m_map
        return NativeContactGeometryData(
            kind=1,
            map_domain_min=jnp.asarray(grid.m_domain_min, dtype=dtype),
            map_domain_max=jnp.asarray(grid.m_domain_max, dtype=dtype),
            map_resolution=jnp.asarray(grid.m_resolution, dtype=jnp.int32),
            map_cell_size=jnp.asarray(grid.m_cell_size, dtype=dtype),
            map_inv_cell_size=jnp.asarray(grid.m_inv_cell_size, dtype=dtype),
            map_cells=jnp.asarray(grid.m_cells, dtype=jnp.int32),
            signed_distance_nodes=jnp.asarray(
                grid.m_nodes[self.map.m_signed_distance_field_id], dtype=dtype
            ),
        )

    def local_bounds(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.map.box_min, dtype=dtype), jnp.asarray(self.map.box_max, dtype=dtype)

    def local_bounds_host(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            tuple(float(value) for value in self.map.box_min.tolist()),
            tuple(float(value) for value in self.map.box_max.tolist()),
        )

    def signed_distance_and_normal(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.map.signed_distance_and_normal(x)

    def volume_map(self, **_: object) -> VolumeMapData:
        return self.map.clone_with_fresh_query_buffers()

    def surface_quadrature(self, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        return jnp.asarray(self.surface_points, dtype=dtype), jnp.asarray(self.surface_weights, dtype=dtype)

    def contact_witness_points(self, dtype: jnp.dtype) -> jax.Array:
        return jnp.asarray(self.surface_points, dtype=dtype)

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
