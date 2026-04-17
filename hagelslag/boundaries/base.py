from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix

from .rigid_body import RigidBodyState


@dataclass(slots=True)
class BoundaryInteractionData:
    owner: np.ndarray
    ptr: np.ndarray
    sample_positions: np.ndarray
    sample_volumes: np.ndarray
    pair_velocities: np.ndarray
    displacements: np.ndarray
    dist2: np.ndarray


def _empty_boundary_interactions(particle_count: int, buffers: object) -> BoundaryInteractionData:
    return BoundaryInteractionData(
        owner=np.empty(0, dtype=np.int32),
        ptr=np.zeros(particle_count + 1, dtype=np.int64),
        sample_positions=np.empty((0, 3), dtype=np.float64),
        sample_volumes=np.empty(0, dtype=np.float64),
        pair_velocities=buffers.boundary_pair_velocity_buf[:0],
        displacements=buffers.boundary_displacements_buf[:0],
        dist2=buffers.boundary_dist2_buf[:0],
    )


def _pack_pairs_by_owner(
    owner: np.ndarray,
    neighbor: np.ndarray,
    owner_count: int,
    neighbor_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if owner.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.zeros(owner_count + 1, dtype=np.int64),
        )
    packed = coo_matrix(
        (np.ones(owner.shape[0], dtype=np.uint8), (owner, neighbor)),
        shape=(owner_count, neighbor_count),
    ).tocsr()
    ptr = packed.indptr.astype(np.int64, copy=False)
    counts = np.diff(ptr)
    owner_grouped = np.repeat(np.arange(owner_count, dtype=np.int32), counts)
    neighbor_grouped = packed.indices.astype(np.int32, copy=False)
    return owner_grouped, neighbor_grouped, ptr


class BoundaryModel(ABC):
    def __init__(self, rigid_body: RigidBodyState) -> None:
        self.rigid_body = rigid_body

    @property
    def sample_positions(self) -> np.ndarray:
        return np.empty((0, 3), dtype=np.float64)

    @property
    def sample_volumes(self) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def reset(self) -> None:
        pass

    def initialize_fluid_state(self, particle_count: int) -> None:
        del particle_count

    def project_particles(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        del positions, velocities

    def prepare_boundary_interactions(
        self,
        fluid_positions: np.ndarray,
        boundary_owner: np.ndarray,
        boundary_neighbor: np.ndarray,
        particle_count: int,
        buffers: object,
    ) -> BoundaryInteractionData:
        if boundary_owner.size == 0:
            return _empty_boundary_interactions(particle_count, buffers)

        owner_grouped, neighbor_grouped, ptr = _pack_pairs_by_owner(
            np.asarray(boundary_owner, dtype=np.int32),
            np.asarray(boundary_neighbor, dtype=np.int32),
            particle_count,
            self.sample_positions.shape[0],
        )
        interaction_count = owner_grouped.shape[0]
        buffers.ensure_boundary_pair_capacity(interaction_count)
        buffers.boundary_owner_buf[:interaction_count] = owner_grouped
        owner = buffers.boundary_owner_buf[:interaction_count]
        sample_positions = self.sample_positions[neighbor_grouped]
        sample_volumes = self.sample_volumes[neighbor_grouped]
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

    def point_velocities(self, points: np.ndarray) -> np.ndarray:
        return self.rigid_body.point_velocity(points)

    @abstractmethod
    def update_for_fluid(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        pass
