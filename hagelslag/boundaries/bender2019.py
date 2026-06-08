from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .base import BoundaryInteractionData, BoundaryModel, _empty_boundary_interactions
from .rigid_body import RigidBodyState
from .volume_map import (
    BoxVolumeMap,
    box_signed_distance_and_normal,
    open_box_signed_distance_and_normal,
    query_cubic_lagrange_field,
    query_cubic_lagrange_field_and_gradient,
)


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

    @property
    def rigid_position(self) -> jnp.ndarray:
        return self.rigid_body.position

    @property
    def rigid_velocity(self) -> jnp.ndarray:
        return self.rigid_body.velocity

    @property
    def rigid_angular_velocity(self) -> jnp.ndarray:
        return self.rigid_body.angular_velocity

    def with_rigid_body(self, rigid_body: RigidBodyState) -> "Bender2019RuntimeData":
        return Bender2019RuntimeData(
            rigid_body=rigid_body,
            box_min=self.box_min,
            box_max=self.box_max,
            map_domain_min=self.map_domain_min,
            map_domain_max=self.map_domain_max,
            map_resolution=self.map_resolution,
            map_cell_size=self.map_cell_size,
            map_inv_cell_size=self.map_inv_cell_size,
            map_cells=self.map_cells,
            signed_distance_nodes=self.signed_distance_nodes,
            boundary_volume_nodes=self.boundary_volume_nodes,
            surface_local_points=self.surface_local_points,
            surface_weights=self.surface_weights,
            support_radius=self.support_radius,
            particle_radius=self.particle_radius,
            map_thickness=self.map_thickness,
            solid_inside=self.solid_inside,
            closed_faces=self.closed_faces,
        )

    @classmethod
    def from_boundary_model(
        cls,
        model: "BoundaryModelBender2019",
        dtype: jnp.dtype,
    ) -> "Bender2019RuntimeData":
        volume_map = model.m_map
        grid = volume_map.m_map
        key = (
            id(grid),
            str(jnp.asarray(0.0, dtype=dtype).dtype),
            tuple(float(v) for v in jnp.asarray(model.rigid_body.position).tolist()),
            tuple(float(v) for v in jnp.asarray(model.rigid_body.rotation).reshape(-1).tolist()),
            tuple(float(v) for v in jnp.asarray(model.rigid_body.velocity).tolist()),
            tuple(float(v) for v in jnp.asarray(model.rigid_body.angular_velocity).tolist()),
            float(jnp.asarray(model.rigid_body.mass)),
            tuple(float(v) for v in jnp.asarray(model.rigid_body.body_inertia_inverse).reshape(-1).tolist()),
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


def volume_map_surface_samples(volume_map: BoxVolumeMap, dtype: jnp.dtype) -> tuple[jnp.ndarray, jnp.ndarray]:
    grid = volume_map.m_map
    node_positions = jnp.asarray(grid.m_node_positions, dtype=dtype)
    signed_distance, normal = volume_map.signed_distance_and_normal(node_positions)
    signed_distance = jnp.asarray(signed_distance, dtype=dtype)
    normal = jnp.asarray(normal, dtype=dtype)
    surface_points = node_positions - signed_distance[:, None] * normal
    band = jnp.asarray(jnp.max(grid.m_cell_size), dtype=dtype)
    cell_volume = jnp.asarray(jnp.prod(grid.m_cell_size), dtype=dtype)
    shell_weight = jnp.maximum(1.0 - jnp.abs(signed_distance) / jnp.maximum(band, 1.0e-12), 0.0)
    return surface_points, shell_weight * cell_volume / jnp.maximum(band, 1.0e-12)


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

    def with_body(self, index: int, body: Bender2019RuntimeData) -> "Bender2019BoundarySet":
        bodies = list(self.bodies)
        bodies[index] = body
        return Bender2019BoundarySet(tuple(bodies))

    @property
    def rigid_body(self) -> RigidBodyState:
        if not self.bodies:
            raise ValueError("Bender2019BoundarySet must contain at least one body.")
        return self.bodies[0].rigid_body


@jax.jit
def query_bender_boundary_volume(data: Bender2019RuntimeData, local_x: jnp.ndarray) -> jnp.ndarray:
    return query_cubic_lagrange_field(
        local_x,
        data.map_domain_min,
        data.map_domain_max,
        data.map_resolution,
        data.map_cell_size,
        data.map_inv_cell_size,
        data.map_cells,
        data.boundary_volume_nodes,
    )


@jax.jit
def query_bender_signed_distance_and_normal(
    data: Bender2019RuntimeData,
    local_x: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    dist, gradient = query_cubic_lagrange_field_and_gradient(
        local_x,
        data.map_domain_min,
        data.map_domain_max,
        data.map_resolution,
        data.map_cell_size,
        data.map_inv_cell_size,
        data.map_cells,
        data.signed_distance_nodes,
    )
    normal_length = jnp.linalg.norm(gradient, axis=1, keepdims=True)
    normal = gradient / jnp.maximum(normal_length, 1.0e-12)
    return dist, normal


@jax.jit
def query_bender_box_signed_distance_and_normal(
    data: Bender2019RuntimeData,
    local_x: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    if all(data.closed_faces):
        dist, normal = box_signed_distance_and_normal(local_x, data.box_min, data.box_max, data.map_thickness)
    else:
        dist, normal = open_box_signed_distance_and_normal(
            local_x,
            data.box_min,
            data.box_max,
            jnp.asarray(data.closed_faces, dtype=jnp.bool_),
            data.map_thickness,
        )
    if data.solid_inside:
        dist = -dist
        normal = -normal
    return dist, normal


@jax.jit
def compute_bender_boundary_state(
    data: Bender2019RuntimeData,
    positions: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    local = data.rigid_body.world_to_local(positions)
    dist, normal = query_bender_box_signed_distance_and_normal(data, local)
    volume = query_bender_boundary_volume(data, local)
    normal_length = jnp.linalg.norm(normal, axis=1)
    active = (
        (dist > 0.0)
        & (dist < data.support_radius)
        & jnp.isfinite(volume)
        & (volume > 0.0)
        & (normal_length > 1.0e-9)
    )
    d = jnp.maximum(dist + 0.5 * data.particle_radius, 2.0 * data.particle_radius)
    local_xj = local - d[:, None] * normal
    local_xj = jnp.where(active[:, None], local_xj, local)
    volume = jnp.where(active, volume, 0.0)
    return active, volume, local_xj, positions - data.rigid_body.local_to_world(local_xj)


@jax.jit
def bender_point_velocity(data: Bender2019RuntimeData, points: jnp.ndarray) -> jnp.ndarray:
    return data.rigid_body.point_velocity(points)


@jax.jit
def bender_point_velocity_local(data: Bender2019RuntimeData, local_points: jnp.ndarray) -> jnp.ndarray:
    world_points = data.rigid_body.local_to_world(local_points)
    return data.rigid_body.point_velocity(world_points)


def bender_point_velocity_by_body(
    data: Bender2019RuntimeData | Bender2019BoundarySet,
    body_id: jnp.ndarray,
    points: jnp.ndarray,
) -> jnp.ndarray:
    if isinstance(data, Bender2019BoundarySet):
        velocity = jnp.zeros_like(points)
        for index, body in enumerate(data.bodies):
            body_velocity = bender_point_velocity(body, points)
            velocity = velocity + jnp.where((body_id == index)[:, None], body_velocity, 0.0)
        return velocity
    return bender_point_velocity(data, points)


class BoundaryModelBender2019(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        box_min = jnp.asarray(config.domain_min)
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
        self.m_boundaryVolume = jnp.empty(0, dtype=self.dtype)
        self.m_boundaryXj = jnp.empty((0, 3), dtype=self.dtype)
        self._active_owner = jnp.empty(0, dtype=jnp.int32)
        self._active_boundaryVolume = jnp.empty(0, dtype=self.dtype)
        self._active_boundaryXj = jnp.empty((0, 3), dtype=self.dtype)
        self._active_count = 0
        self.m_maxDist = 0.0
        self.m_maxVel = 0.0

    @property
    def sample_positions(self) -> jax.Array:
        return jnp.empty((0, 3), dtype=self.dtype)

    @property
    def sample_volumes(self) -> jax.Array:
        return jnp.empty(0, dtype=self.dtype)

    def initialize_fluid_state(self, particle_count: int) -> None:
        self.m_boundaryVolume = jnp.zeros(particle_count, dtype=self.dtype)
        self.m_boundaryXj = jnp.zeros((particle_count, 3), dtype=self.dtype)
        self._active_owner = jnp.empty(particle_count, dtype=jnp.int32)
        self._active_boundaryVolume = jnp.empty(particle_count, dtype=self.dtype)
        self._active_boundaryXj = jnp.empty((particle_count, 3), dtype=self.dtype)
        self._active_count = 0

    def reset(self) -> None:
        self.m_maxDist = 0.0
        self.m_maxVel = 0.0
        self.m_boundaryVolume = jnp.zeros_like(self.m_boundaryVolume)
        self.m_boundaryXj = jnp.zeros_like(self.m_boundaryXj)
        self._active_count = 0

    def update_for_fluid(self, positions: jax.Array, velocities: jax.Array) -> None:
        del velocities
        positions = jnp.asarray(positions, dtype=self.dtype)
        if self.m_boundaryVolume.shape[0] != positions.shape[0]:
            self.initialize_fluid_state(positions.shape[0])
        local_xi = self.rigid_body.world_to_local(positions)
        dist, normal_local, boundary_volume = self.m_map.query_boundary_state(local_xi, need_volume=True)
        normal_length = jnp.linalg.norm(normal_local, axis=1)
        valid = (
            (dist > 0.0)
            & (dist < self.config.support_radius)
            & jnp.isfinite(boundary_volume)
            & (boundary_volume > 0.0)
            & (normal_length > 1.0e-9)
        )
        owner = jnp.nonzero(valid, size=positions.shape[0], fill_value=0)[0].astype(jnp.int32)
        active_count = int(jnp.sum(valid.astype(jnp.int32)))
        d = jnp.maximum(dist + 0.5 * self.config.particle_radius, 2.0 * self.config.particle_radius)
        local_xj = local_xi - d[:, None] * normal_local
        active_xj = self.rigid_body.local_to_world(local_xj)
        active_volume = jnp.where(valid, boundary_volume, 0.0)
        self.m_boundaryVolume = active_volume
        self.m_boundaryXj = jnp.where(valid[:, None], active_xj, 0.0)
        self._active_owner = owner
        self._active_boundaryVolume = active_volume[owner]
        self._active_boundaryXj = active_xj[owner]
        self._active_count = active_count

    def prepare_boundary_interactions(
        self,
        fluid_positions: jax.Array,
        boundary_owner: jax.Array,
        boundary_neighbor: jax.Array,
        particle_count: int,
        buffers: object,
    ) -> BoundaryInteractionData:
        del boundary_owner, boundary_neighbor
        if self._active_count == 0:
            return _empty_boundary_interactions(particle_count, buffers, self.dtype)
        owner = self._active_owner[: self._active_count]
        sample_positions = self._active_boundaryXj[: self._active_count]
        sample_volumes = self._active_boundaryVolume[: self._active_count]
        displacements = jnp.asarray(fluid_positions, dtype=sample_positions.dtype)[owner] - sample_positions
        pair_velocities = self.rigid_body.point_velocity(sample_positions)
        dist2 = jnp.einsum("ij,ij->i", displacements, displacements)
        counts = jnp.bincount(owner, length=particle_count)
        ptr = jnp.concatenate((jnp.zeros(1, dtype=jnp.int32), jnp.cumsum(counts).astype(jnp.int32)))
        return BoundaryInteractionData(
            owner=owner,
            ptr=ptr,
            sample_positions=sample_positions,
            sample_volumes=sample_volumes,
            pair_velocities=pair_velocities,
            displacements=displacements,
            dist2=dist2,
        )
