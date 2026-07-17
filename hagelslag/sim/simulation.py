from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..runtime.config import DamBreakConfig, RigidBodySimulationConfig
from ..runtime.state import SimulationState

if TYPE_CHECKING:
    from ..solvers.dfsph import DFSPH
    from .rigid_body_simulation import RigidBodySimulationState


class Simulation:
    def __init__(
        self,
        config: DamBreakConfig | RigidBodySimulationConfig,
        time_step: "DFSPH | None" = None,
    ) -> None:
        self.config = replace(config)
        if time_step is not None:
            self.time_step = time_step
            return

        if isinstance(self.config, RigidBodySimulationConfig):
            from .rigid_body_simulation import RigidBodySimulation

            self.time_step = RigidBodySimulation(self.config)
            return

        from ..solvers.registry import create_time_step

        self.time_step = create_time_step(self.config)

    def step(self, *, debug: bool = False) -> SimulationState | "RigidBodySimulationState":
        if isinstance(self.config, RigidBodySimulationConfig):
            return self.time_step.step()
        return self.time_step.step(debug=debug)

    def run(
        self, steps: int, save_every: int = 0, log_every: int = 0
    ) -> list[SimulationState] | list["RigidBodySimulationState"]:
        return self.time_step.run(steps=steps, save_every=save_every, log_every=log_every)

    def write_output_bundle(
        self,
        output_dir: str | Path | None = None,
        snapshots: list[SimulationState] | list["RigidBodySimulationState"] | None = None,
    ) -> Path:
        target = Path(output_dir) if output_dir is not None else self.config.output_path
        target.mkdir(parents=True, exist_ok=True)
        config_payload = asdict(self.config)
        (target / "config.json").write_text(json.dumps(config_payload, indent=2))

        if isinstance(self.config, RigidBodySimulationConfig):
            for state in snapshots or []:
                np.savez_compressed(
                    target / f"snapshot_{state.step:05d}.npz",
                    positions=state.positions,
                    rotations=state.rotations,
                    velocities=state.velocities,
                    angular_velocities=state.angular_velocities,
                    time=np.asarray(state.time, dtype=np.float64),
                    step=np.asarray(state.step, dtype=np.int32),
                )
            np.savez_compressed(
                target / "final_state.npz",
                positions=self.time_step.positions,
                rotations=self.time_step.rotations,
                velocities=self.time_step.velocities,
                angular_velocities=self.time_step.angular_velocities,
            )
            return target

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
