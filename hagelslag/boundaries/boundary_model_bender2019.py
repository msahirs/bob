from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .base import BoundaryModel
from .rigid_body import RigidBodyState
from .rigid_geometry import BoxGeometry, RigidBodyDefinition, RigidGeometry, VolumeMapData
from .volume_map import BoxVolumeMap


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
    size = tuple(float(v) for v in (jnp.asarray(volume_map.box_max) - jnp.asarray(volume_map.box_min)).tolist())
    center = 0.5 * (jnp.asarray(volume_map.box_min, dtype=dtype) + jnp.asarray(volume_map.box_max, dtype=dtype))
    points, weights = BoxGeometry(size).surface_quadrature(dtype)
    return points + center, weights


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

    @classmethod
    def from_geometry(
        cls,
        geometry: RigidGeometry,
        rigid_body: RigidBodyState,
        volume_map: VolumeMapData,
        dtype: jnp.dtype,
    ) -> "Bender2019RuntimeData":
        grid = volume_map.m_map
        surface_local_points, surface_weights = geometry.surface_quadrature(dtype)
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
    from the solver's boundary_model) plus any configured dynamic rigid bodies
    (solid_inside volume maps, config.rigid_bodies). Returns a single runtime data
    object when there are no dynamic bodies, otherwise a Bender2019BoundarySet."""
    container = Bender2019RuntimeData.from_boundary_model(boundary_model, dtype)
    dynamic_bodies = tuple(_build_dynamic_body(config, definition, dtype) for definition in config.rigid_bodies)
    if not dynamic_bodies:
        return container
    return Bender2019BoundarySet((container, *dynamic_bodies))


def _build_dynamic_body(
    config: DamBreakConfig, definition: RigidBodyDefinition, dtype: jnp.dtype
) -> Bender2019RuntimeData:
    return _build_dynamic_body_from_parameters(
        definition,
        dtype,
        support_radius=float(config.support_radius),
        particle_radius=float(config.particle_radius),
        map_resolution=config.boundary_map_resolution,
        map_thickness=float(config.boundary_map_thickness),
        cache_dir=None if config.boundary_cache_path is None else str(config.boundary_cache_path),
    )


def _build_dynamic_body_from_parameters(
    definition: RigidBodyDefinition,
    dtype: jnp.dtype,
    *,
    support_radius: float,
    particle_radius: float,
    map_resolution: tuple[int, int, int],
    map_thickness: float,
    cache_dir: str | None,
) -> Bender2019RuntimeData:
    geometry = definition.geometry
    mass, inertia_inverse = geometry.mass_properties(definition.density, dtype)
    rigid_body = RigidBodyState.from_mass_properties(
        center=jnp.asarray(definition.center, dtype=dtype),
        mass=mass,
        body_inertia_inverse=inertia_inverse,
        rotation=None if definition.rotation is None else jnp.asarray(definition.rotation, dtype=dtype),
        velocity=jnp.asarray(definition.velocity, dtype=dtype),
        angular_velocity=jnp.asarray(definition.angular_velocity, dtype=dtype),
    )
    volume_map = geometry.volume_map(
        support_radius=support_radius,
        particle_radius=particle_radius,
        map_resolution=jnp.asarray(map_resolution, dtype=jnp.int32),
        map_thickness=map_thickness,
        cache_dir=cache_dir,
    )
    return Bender2019RuntimeData.from_geometry(geometry, rigid_body, volume_map, dtype)
