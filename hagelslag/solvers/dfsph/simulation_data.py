from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class DFSPHSimulationData:
    density_adv: np.ndarray
    factors: np.ndarray
    pressure_accel: np.ndarray
    pressure_rho2: np.ndarray
    pressure_rho2_v: np.ndarray

    @classmethod
    def allocate(cls, particle_count: int) -> DFSPHSimulationData:
        return cls(
            density_adv=np.zeros(particle_count, dtype=np.float64),
            factors=np.zeros(particle_count, dtype=np.float64),
            pressure_accel=np.zeros((particle_count, 3), dtype=np.float64),
            pressure_rho2=np.zeros(particle_count, dtype=np.float64),
            pressure_rho2_v=np.zeros(particle_count, dtype=np.float64),
        )

    def reorder(self, order: np.ndarray) -> None:
        order = np.asarray(order, dtype=np.intp)
        self.density_adv = np.take(self.density_adv, order, axis=0)
        self.factors = np.take(self.factors, order, axis=0)
        self.pressure_accel = np.take(self.pressure_accel, order, axis=0)
        self.pressure_rho2 = np.take(self.pressure_rho2, order, axis=0)
        self.pressure_rho2_v = np.take(self.pressure_rho2_v, order, axis=0)