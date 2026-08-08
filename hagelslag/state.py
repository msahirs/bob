from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SimulationState:
    positions: Any
    velocities: Any
    densities: Any
    pressure: Any
    time: float
    step: int
