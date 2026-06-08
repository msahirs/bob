from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .runtime.config import DamBreakConfig
from .runtime.state import SimulationState
from .solvers.dfsph import DFSPH


class Simulation:
    def __init__(self, config: DamBreakConfig, time_step: DFSPH | None = None) -> None:
        self.config = replace(config)
        if time_step is not None:
            self.time_step = time_step
            return

        method = str(self.config.solver_method).strip().lower()
        if method == "dfsph":
            from .solvers.dfsph import DFSPH

            self.time_step = DFSPH(self.config)
            return
        raise ValueError(f"Unsupported solver_method: {self.config.solver_method}")

    def step(self, *, debug: bool = False) -> SimulationState:
        return self.time_step.step(debug=debug)

    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        return self.time_step.run(steps=steps, save_every=save_every, log_every=log_every)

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
            positions=self.time_step.positions,
            velocities=self.time_step.velocities,
            densities=self.time_step.densities,
            boundary_positions=self.time_step.boundary_positions,
            boundary_volumes=self.time_step.boundary_volumes,
        )
        return target
