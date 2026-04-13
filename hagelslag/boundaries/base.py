from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .rigid_body import RigidBodyState


@dataclass(slots=True)
class VolumeMapBoundaryData:
    owner: np.ndarray
    xj: np.ndarray
    volume: np.ndarray
    velocity: np.ndarray


class BoundaryModel(ABC):
    def __init__(self, rigid_body: RigidBodyState) -> None:
        self.rigid_body = rigid_body

    @property
    def uses_explicit_neighbors(self) -> bool:
        return False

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

    def volume_map_data(self) -> VolumeMapBoundaryData:
        return VolumeMapBoundaryData(
            owner=np.empty(0, dtype=np.int32),
            xj=np.empty((0, 3), dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            velocity=np.empty((0, 3), dtype=np.float64),
        )

    def point_velocities(self, points: np.ndarray) -> np.ndarray:
        return self.rigid_body.point_velocity(points)

    @abstractmethod
    def update_for_fluid(self, positions: np.ndarray, velocities: np.ndarray) -> None:
        pass
