from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .base import BoundaryModel
from .rigid_body import RigidBodyState
from .volume_map import BoxVolumeMap, _legendre_gauss


_VOLUME_MAP_CACHE: dict[
    tuple[tuple[float, ...], tuple[float, ...], str, float, float, tuple[int, ...], float, bool, tuple[bool, ...]],
    BoxVolumeMap,
] = {}
_BENDER_RUNTIME_CACHE: dict[tuple[object, ...], "Bender2019RuntimeData"] = {}


def _volume_map_key(
    box_min: jax.Array,
    box_max: jax.Array,
    support_radius: float,
    particle_radius: float,
    map_resolution: jax.Array,
    map_thickness: float,
    solid_inside: bool,
    closed_faces: tuple[bool, ...],
) -> tuple[tuple[float, ...], tuple[float, ...], str, float, float, tuple[int, ...], float, bool, tuple[bool, ...]]:
    box_min_array = jnp.asarray(box_min)
    box_max_array = jnp.asarray(box_max)
    return (
        tuple(float(v) for v in box_min_array.tolist()),
        tuple(float(v) for v in box_max_array.tolist()),
        str(box_min_array.dtype),
        float(support_radius),
        float(particle_radius),
        tuple(int(v) for v in jnp.asarray(map_resolution).tolist()),
        float(map_thickness),
        bool(solid_inside),
        tuple(bool(v) for v in closed_faces),
    )


def _cached_box_volume_map(
    *,
    box_min: jax.Array,
    box_max: jax.Array,
    support_radius: float,
    particle_radius: float,
    map_resolution: jax.Array,
    map_thickness: float,
    solid_inside: bool = False,
    closed_faces: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True),
    cache_dir: str | None,
) -> BoxVolumeMap:
    key = _volume_map_key(
        box_min,
        box_max,
        support_radius,
        particle_radius,
        map_resolution,
        map_thickness,
        solid_inside,
        closed_faces,
    )
    volume_map = _VOLUME_MAP_CACHE.get(key)
    if volume_map is None:
        volume_map = BoxVolumeMap(
            box_min=box_min,
            box_max=box_max,
            support_radius=support_radius,
            particle_radius=particle_radius,
            map_resolution=map_resolution,
            map_thickness=map_thickness,
            solid_inside=solid_inside,
            closed_faces=closed_faces,
            cache_dir=cache_dir,
        )
        _VOLUME_MAP_CACHE[key] = volume_map
    return volume_map.clone_with_fresh_query_buffers()


def volume_map_surface_samples(volume_map: BoxVolumeMap, dtype: jnp.dtype) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact tensor-product quadrature on all six geometric box faces.

    The volume map's thickness belongs to the SPH boundary-volume field; rigid
    contact uses the configured solid geometry itself.  Gauss points avoid
    duplicated edge/corner area and integrate the surface pressure moments
    needed for force and torque exactly for a box.
    """
    lo = jnp.asarray(volume_map.box_min, dtype=dtype)
    hi = jnp.asarray(volume_map.box_max, dtype=dtype)
    nodes, line_weights = _legendre_gauss(8, dtype)
    u = 0.5 * (nodes + 1.0)
    a, b = jnp.meshgrid(u, u, indexing="ij")
    wa, wb = jnp.meshgrid(line_weights, line_weights, indexing="ij")
    uv = jnp.stack((a.reshape(-1), b.reshape(-1)), axis=1)
    unit_weights = 0.25 * (wa * wb).reshape(-1)
    points = []
    weights = []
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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class Bender2019RuntimeData:
    rigid_body: RigidBodyState
    box_min: jnp.ndarray
    box_max: jnp.ndarray
    map_domain_min: jnp.ndarray
    map_domain_max: jnp.ndarray
    map_resolution: jnp.ndarray
    map_cell_size: jnp.ndarray
    map_inv_cell_size: jnp.ndarray
    map_cells: jnp.ndarray
    signed_distance_nodes: jnp.ndarray
    boundary_volume_nodes: jnp.ndarray
    # Surface quadrature points (local frame) on the body's geometric surface
    # and their area weights, precomputed once for the box.
    # Used by the rigid-vs-static-container face-contact solver.
    surface_local_points: jnp.ndarray
    surface_weights: jnp.ndarray
    support_radius: float
    particle_radius: float
    map_thickness: float
    solid_inside: bool = False
    closed_faces: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True)

    def tree_flatten(
        self,
    ) -> tuple[tuple[jnp.ndarray, ...], tuple[float, float, float, bool, tuple[bool, bool, bool, bool, bool, bool]]]:
        return (
            (
                self.rigid_body,
                self.box_min,
                self.box_max,
                self.map_domain_min,
                self.map_domain_max,
                self.map_resolution,
                self.map_cell_size,
                self.map_inv_cell_size,
                self.map_cells,
                self.signed_distance_nodes,
                self.boundary_volume_nodes,
                self.surface_local_points,
                self.surface_weights,
            ),
            (self.support_radius, self.particle_radius, self.map_thickness, self.solid_inside, self.closed_faces),
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[float, float, float, bool, tuple[bool, bool, bool, bool, bool, bool]],
        children: tuple[jnp.ndarray, ...],
    ) -> "Bender2019RuntimeData":
        return cls(*children, *aux_data)

    def with_rigid_body(self, rigid_body: RigidBodyState) -> "Bender2019RuntimeData":
        """Returns a copy with the rigid body pose replaced (all volume-map /
        surface-sample fields shared)."""
        from dataclasses import replace

        return replace(self, rigid_body=rigid_body)

    @classmethod
    def from_boundary_model(
        cls,
        model: "BoundaryModelBender2019",
        dtype: jnp.dtype,
    ) -> "Bender2019RuntimeData":
        volume_map = model.m_map
        key = (
            id(volume_map.m_map),
            str(jnp.asarray(0.0, dtype=dtype).dtype),
            id(model.rigid_body),
            bool(model.rigid_body.dynamic),
            bool(volume_map.solid_inside),
            tuple(bool(v) for v in volume_map.closed_faces),
        )
        cached = _BENDER_RUNTIME_CACHE.get(key)
        if cached is not None:
            return cached
        data = cls.from_volume_map(volume_map, model.rigid_body, dtype)
        _BENDER_RUNTIME_CACHE[key] = data
        return data

    @classmethod
    def from_volume_map(
        cls,
        volume_map: BoxVolumeMap,
        rigid_body: RigidBodyState,
        dtype: jnp.dtype,
    ) -> "Bender2019RuntimeData":
        grid = volume_map.m_map
        surface_local_points, surface_weights = volume_map_surface_samples(volume_map, dtype)
        return cls(
            rigid_body=rigid_body,
            box_min=jnp.asarray(volume_map.box_min, dtype=dtype),
            box_max=jnp.asarray(volume_map.box_max, dtype=dtype),
            map_domain_min=jnp.asarray(grid.m_domain_min, dtype=dtype),
            map_domain_max=jnp.asarray(grid.m_domain_max, dtype=dtype),
            map_resolution=jnp.asarray(grid.m_resolution, dtype=jnp.int32),
            map_cell_size=jnp.asarray(grid.m_cell_size, dtype=dtype),
            map_inv_cell_size=jnp.asarray(grid.m_inv_cell_size, dtype=dtype),
            map_cells=jnp.asarray(grid.m_cells, dtype=jnp.int32),
            signed_distance_nodes=jnp.asarray(grid.m_nodes[volume_map.m_signed_distance_field_id], dtype=dtype),
            boundary_volume_nodes=jnp.asarray(grid.m_nodes[volume_map.m_boundary_volume_field_id], dtype=dtype),
            surface_local_points=surface_local_points,
            surface_weights=surface_weights,
            support_radius=float(volume_map.support_radius),
            particle_radius=float(volume_map.particle_radius),
            map_thickness=float(volume_map.map_thickness),
            solid_inside=bool(volume_map.solid_inside),
            closed_faces=tuple(bool(v) for v in volume_map.closed_faces),
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class Bender2019BoundarySet:
    bodies: tuple[Bender2019RuntimeData, ...]

    def tree_flatten(self) -> tuple[tuple[Bender2019RuntimeData, ...], None]:
        return self.bodies, None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[Bender2019RuntimeData, ...]) -> "Bender2019BoundarySet":
        del aux_data
        return cls(tuple(children))

    @property
    def rigid_body(self) -> RigidBodyState:
        if not self.bodies:
            raise ValueError("Bender2019BoundarySet must contain at least one body.")
        return self.bodies[0].rigid_body


class BoundaryModelBender2019(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        box_min = jnp.asarray(config.domain_min, dtype=jnp.asarray(0.0).dtype)
        box_max = jnp.asarray(config.domain_max, dtype=box_min.dtype)
        rigid_body = RigidBodyState.identity_box(box_min, box_max)
        super().__init__(rigid_body, box_min.dtype)
        self.config = config
        self.m_map = _cached_box_volume_map(
            box_min=box_min - self.rigid_body.position,
            box_max=box_max - self.rigid_body.position,
            support_radius=config.support_radius,
            particle_radius=config.particle_radius,
            map_resolution=jnp.asarray(config.boundary_map_resolution, dtype=jnp.int32),
            map_thickness=config.boundary_map_thickness,
            solid_inside=False,
            cache_dir=None if config.boundary_cache_path is None else str(config.boundary_cache_path),
        )

    @property
    def sample_positions(self) -> jax.Array:
        return jnp.empty((0, 3), dtype=self.dtype)

    @property
    def sample_volumes(self) -> jax.Array:
        return jnp.empty(0, dtype=self.dtype)

    def initialize_fluid_state(self, particle_count: int) -> None:
        del particle_count


def bender_bodies(bender: "Bender2019RuntimeData | Bender2019BoundarySet | None") -> tuple[Bender2019RuntimeData, ...]:
    """Normalizes a single runtime data or a boundary set to a tuple of bodies."""
    if bender is None:
        return ()
    if isinstance(bender, Bender2019BoundarySet):
        return bender.bodies
    return (bender,)


def build_bender_boundary_set(
    config: DamBreakConfig,
    boundary_model: "BoundaryModelBender2019",
    dtype: jnp.dtype,
) -> Bender2019RuntimeData | Bender2019BoundarySet:
    """Builds the Bender boundary set for a scene: the static container (body 0,
    from the solver's boundary_model) plus any configured dynamic rigid cubes
    (solid_inside volume maps, config.rigid_cubes). Returns a single runtime data
    object when there are no cubes, otherwise a Bender2019BoundarySet."""
    container = Bender2019RuntimeData.from_boundary_model(boundary_model, dtype)
    cubes = tuple(_build_cube_body(config, spec, dtype) for spec in config.rigid_cubes)
    if not cubes:
        return container
    return Bender2019BoundarySet((container, *cubes))


def _build_cube_body(config: DamBreakConfig, spec: dict, dtype: jnp.dtype) -> Bender2019RuntimeData:
    """Builds a dynamic rigid cube as a solid_inside Bender volume map."""
    center = jnp.asarray(spec["center"], dtype=dtype)
    size = jnp.asarray(spec["size"], dtype=dtype)
    density = float(spec["density"])
    rigid_body = RigidBodyState.dynamic_box(center=center, size=size, density=density)
    volume_map = BoxVolumeMap(
        box_min=-0.5 * size,
        box_max=0.5 * size,
        support_radius=float(config.support_radius),
        particle_radius=float(config.particle_radius),
        map_resolution=jnp.asarray(config.boundary_map_resolution, dtype=jnp.int32),
        map_thickness=float(config.boundary_map_thickness),
        solid_inside=True,
        cache_dir=None if config.boundary_cache_path is None else str(config.boundary_cache_path),
    )
    return Bender2019RuntimeData.from_volume_map(volume_map, rigid_body, dtype)
