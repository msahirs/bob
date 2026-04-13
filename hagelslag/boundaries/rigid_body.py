from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RigidBodyState:
    position: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    angular_velocity: np.ndarray
    dynamic: bool = False
    animated: bool = False

    @classmethod
    def identity_box(cls, domain_min: np.ndarray, domain_max: np.ndarray) -> "RigidBodyState":
        center = 0.5 * (np.asarray(domain_min, dtype=np.float64) + np.asarray(domain_max, dtype=np.float64))
        return cls(
            position=center,
            rotation=np.eye(3, dtype=np.float64),
            velocity=np.zeros(3, dtype=np.float64),
            angular_velocity=np.zeros(3, dtype=np.float64),
            dynamic=False,
            animated=False,
        )

    def world_to_local(self, points: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if out is None:
            return (points - self.position[None, :]) @ self.rotation
        np.subtract(points, self.position[None, :], out=out)
        np.matmul(out, self.rotation, out=out)
        return out

    def local_to_world(self, points: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if out is None:
            return points @ self.rotation.T + self.position[None, :]
        np.matmul(points, self.rotation.T, out=out)
        out += self.position[None, :]
        return out

    def rotate_local_to_world(self, vectors: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float64)
        if out is None:
            return vectors @ self.rotation.T
        np.matmul(vectors, self.rotation.T, out=out)
        return out

    def point_velocity(self, points: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if not (self.dynamic or self.animated):
            if out is None:
                return np.zeros_like(points)
            out.fill(0.0)
            return out
        rel = points - self.position[None, :]
        velocity = np.cross(np.broadcast_to(self.angular_velocity, rel.shape), rel)
        if out is None:
            return velocity + self.velocity[None, :]
        out[:] = velocity
        out += self.velocity[None, :]
        return out
