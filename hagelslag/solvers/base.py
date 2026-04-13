from __future__ import annotations

from abc import ABC, abstractmethod

from ..runtime.state import SimulationState


class FluidSolver(ABC):
    @abstractmethod
    def step(self) -> SimulationState:
        raise NotImplementedError

    @abstractmethod
    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        raise NotImplementedError
