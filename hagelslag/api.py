from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .runtime.config import DamBreakConfig
from .runtime.state import SimulationState
from .solvers.dfsph import DFSPHSolver


class HagelslagSimulation:
    def __init__(self, config: DamBreakConfig, solver: DFSPHSolver | None = None) -> None:
        self.config = replace(config)
        self.solver = solver or DFSPHSolver(self.config)

    def step(self) -> SimulationState:
        return self.solver.step()

    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        return self.solver.run(steps=steps, save_every=save_every, log_every=log_every)

    def write_output_bundle(
        self,
        output_dir: str | Path | None = None,
        snapshots: list[SimulationState] | None = None,
    ) -> Path:
        target = Path(output_dir) if output_dir is not None else self.config.output_path
        target.mkdir(parents=True, exist_ok=True)
        config_payload = asdict(self.config)
        (target / "config.json").write_text(json.dumps(config_payload, indent=2))

        for state in snapshots or []:
            np.savez_compressed(
                target / f"snapshot_{state.step:05d}.npz",
                positions=state.positions,
                velocities=state.velocities,
                densities=state.densities,
                time=np.asarray(state.time, dtype=np.float64),
                step=np.asarray(state.step, dtype=np.int32),
            )

        np.savez_compressed(
            target / "final_state.npz",
            positions=self.solver.positions,
            velocities=self.solver.velocities,
            densities=self.solver.densities,
            boundary_positions=self.solver.boundary_positions,
            boundary_volumes=self.solver.boundary_volumes,
        )
        return target
