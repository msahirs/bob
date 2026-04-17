from __future__ import annotations

import numpy as np

from ..runtime.config import DamBreakConfig
from .base import BoundaryInteractionData, BoundaryModel, _empty_boundary_interactions
from .rigid_body import RigidBodyState
from .volume_map import BoxVolumeMap


class BoundaryModelBender2019(BoundaryModel):
    def __init__(self, config: DamBreakConfig) -> None:
        box_min = np.asarray(config.domain_min, dtype=np.float64)
        box_max = np.asarray(config.domain_max, dtype=np.float64)
        rigid_body = RigidBodyState.identity_box(box_min, box_max)
        super().__init__(rigid_body)
        self.config = config
        # Bender et al. 2019 store an implicit map and per-fluid particle
        # arrays boundaryVolume / boundaryXj in the boundary model.
        self.m_map = BoxVolumeMap(
            box_min=box_min - self.rigid_body.position,
            box_max=box_max - self.rigid_body.position,
            support_radius=config.support_radius,
            particle_radius=config.particle_radius,
            map_resolution=np.asarray(config.boundary_map_resolution, dtype=np.int32),
            map_thickness=config.boundary_map_thickness,
        )
        self.m_boundaryVolume = np.empty(0, dtype=np.float64)
        self.m_boundaryXj = np.empty((0, 3), dtype=np.float64)
        self._active_owner = np.empty(0, dtype=np.int32)
        self._active_boundaryVolume = np.empty(0, dtype=np.float64)
        self._active_boundaryXj = np.empty((0, 3), dtype=np.float64)
        self._localXi = np.empty((0, 3), dtype=np.float64)
        self._localXj = np.empty((0, 3), dtype=np.float64)
        self._world_normals = np.empty((0, 3), dtype=np.float64)
        self._active_count = 0
        self.m_maxDist = 0.0
        self.m_maxVel = 0.0

    def initialize_fluid_state(self, particle_count: int) -> None:
        self.m_boundaryVolume = np.zeros(particle_count, dtype=np.float64)
        self.m_boundaryXj = np.zeros((particle_count, 3), dtype=np.float64)
        self._active_owner = np.empty(particle_count, dtype=np.int32)
        self._active_boundaryVolume = np.empty(particle_count, dtype=np.float64)
        self._active_boundaryXj = np.empty((particle_count, 3), dtype=np.float64)
        self._localXi = np.empty((particle_count, 3), dtype=np.float64)
        self._localXj = np.empty((particle_count, 3), dtype=np.float64)
        self._world_normals = np.empty((particle_count, 3), dtype=np.float64)
        self._active_count = 0

    def reset(self) -> None:
        self.m_maxDist = 0.0
        self.m_maxVel = 0.0
        if self._active_count:
            owner = self._active_owner[: self._active_count]
            self.m_boundaryVolume[owner] = 0.0
            self.m_boundaryXj[owner] = 0.0
            self._active_count = 0

    def project_particles(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        if self.m_boundaryVolume.shape[0] != positions.shape[0]:
            self.initialize_fluid_state(positions.shape[0])

        local_positions = self.rigid_body.world_to_local(positions, out=self._localXi[: positions.shape[0]])
        dist, normal_local = self.m_map.signedDistanceAndNormal(local_positions)
        penetrating = dist <= 0.0
        if not np.any(penetrating):
            return

        penetrating_idx = np.flatnonzero(penetrating)
        normals_world = self.rigid_body.rotate_local_to_world(
            normal_local[penetrating_idx],
            out=self._world_normals[: penetrating_idx.shape[0]],
        )
        lengths = np.linalg.norm(normals_world, axis=1)
        valid = lengths > 1.0e-5
        if not np.any(valid):
            return
        normals_world = normals_world[valid] / lengths[valid, None]
        penetrated_idx = penetrating_idx[valid]
        delta = 2.0 * self.config.particle_radius - dist[penetrated_idx]
        delta = np.minimum(delta, 0.1 * self.config.particle_radius)
        positions[penetrated_idx] += delta[:, None] * normals_world
        # C++ SPlisHSPlasH computeVolumeAndBoundaryX animateParticle branch:
        #   model->getVelocity(i).setZero();
        # Zero all velocity for penetrating particles to match the reference exactly.
        # This is a fallback that "typically never happens" with correct dt, but prevents
        # corner-penetrated particles from accumulating tangential velocity that would
        # carry them into adjacent walls.
        velocities[penetrated_idx] = 0.0

    def update_for_fluid(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        del velocities
        if self.m_boundaryVolume.shape[0] != positions.shape[0]:
            self.initialize_fluid_state(positions.shape[0])
        self.reset()

        localXi = self.rigid_body.world_to_local(positions, out=self._localXi[: positions.shape[0]])
        dist, normal_local, boundaryVolume = self.m_map.queryBoundaryState(localXi, need_volume=True)
        active = (dist > 0.0) & (dist < self.config.support_radius)
        if not np.any(active):
            return

        normal_length = np.linalg.norm(normal_local, axis=1)
        valid = (
            active
            & np.isfinite(boundaryVolume)
            & (boundaryVolume > 0.0)
            & (normal_length > 1.0e-9)
        )
        if not np.any(valid):
            return

        owner = np.flatnonzero(valid).astype(np.int32, copy=False)
        active_count = owner.shape[0]
        self._active_owner[:active_count] = owner
        active_volume = self._active_boundaryVolume[:active_count]
        active_volume[:] = boundaryVolume[owner]
        d = np.maximum(
            dist[owner] + 0.5 * self.config.particle_radius,
            2.0 * self.config.particle_radius,
        )
        local_xj = self._localXj[:active_count]
        np.multiply(d[:, None], normal_local[owner], out=local_xj)
        np.subtract(localXi[owner], local_xj, out=local_xj)
        active_xj = self.rigid_body.local_to_world(local_xj, out=self._active_boundaryXj[:active_count])

        self.m_boundaryVolume[owner] = active_volume
        self.m_boundaryXj[owner] = active_xj
        self._active_count = active_count

    def prepare_boundary_interactions(
        self,
        fluid_positions: np.ndarray,
        boundary_owner: np.ndarray,
        boundary_neighbor: np.ndarray,
        particle_count: int,
        buffers: object,
    ) -> BoundaryInteractionData:
        del boundary_owner, boundary_neighbor
        if self._active_count == 0:
            return _empty_boundary_interactions(particle_count, buffers)

        interaction_count = self._active_count
        buffers.ensure_boundary_pair_capacity(interaction_count)
        buffers.boundary_owner_buf[:interaction_count] = self._active_owner[:interaction_count]
        owner = buffers.boundary_owner_buf[:interaction_count]
        counts = np.bincount(owner, minlength=particle_count).astype(np.int64, copy=False)
        ptr = np.empty(particle_count + 1, dtype=np.int64)
        ptr[0] = 0
        ptr[1:] = np.cumsum(counts)
        sample_positions = self._active_boundaryXj[:interaction_count]
        sample_volumes = self._active_boundaryVolume[:interaction_count]
        displacements = buffers.boundary_displacements_buf[:interaction_count]
        np.subtract(fluid_positions[owner], sample_positions, out=displacements)
        pair_velocities = buffers.boundary_pair_velocity_buf[:interaction_count]
        self.rigid_body.point_velocity(sample_positions, out=pair_velocities)
        dist2 = buffers.boundary_dist2_buf[:interaction_count]
        np.einsum("ij,ij->i", displacements, displacements, out=dist2)
        return BoundaryInteractionData(
            owner=owner,
            ptr=ptr,
            sample_positions=sample_positions,
            sample_volumes=sample_volumes,
            pair_velocities=pair_velocities,
            displacements=displacements,
            dist2=dist2,
        )
