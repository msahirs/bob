from __future__ import annotations

from time import perf_counter

from hagelslag.simulation import Simulation
from hagelslag.runtime.config import DamBreakConfig


def main() -> None:
    config = DamBreakConfig()
    sim = Simulation(config)
    time_step = sim.time_step
    steps = 10
    t0 = perf_counter()
    sim.run(steps)
    elapsed = perf_counter() - t0
    print(
        f"steps={steps} particles={time_step.positions.shape[0]} "
        f"boundary={time_step.boundary_positions.shape[0]} "
        f"elapsed_s={elapsed:.3f} step_s={elapsed / steps:.4f}"
    )


if __name__ == "__main__":
    main()
