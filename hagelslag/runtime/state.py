from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class SimulationState:
    positions: np.ndarray
    velocities: np.ndarray
    densities: np.ndarray
    pressure: np.ndarray
    time: float
    step: int
