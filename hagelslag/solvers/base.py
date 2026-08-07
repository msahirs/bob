"""Public contract for pluggable fluid solvers.

Method packages own their numerical state and compiled pipeline; orchestration
code depends only on this small lifecycle API.  This is deliberately separate
from any DFSPH-specific pressure, boundary, or FFI data.
"""
from __future__ import annotations

from typing import Protocol

from ..runtime.state import SimulationState


class FluidSolver(Protocol):
    """A stateful fluid solver selected through :mod:`hagelslag.solvers.registry`."""

    def step(self, *, debug: bool = False) -> SimulationState: ...

    def run_steps(self, steps: int, *, debug: bool = False) -> SimulationState: ...

    def close(self) -> None: ...
