from __future__ import annotations

from time import perf_counter

from hagelslag.runtime.config import DamBreakConfig
from hagelslag.solvers.dfsph import DFSPHSolver


def main() -> None:
    config = DamBreakConfig()
    solver = DFSPHSolver(config)
    steps = 10
    t0 = perf_counter()
    solver.run(steps)
    elapsed = perf_counter() - t0
    print(
        f"steps={steps} particles={solver.positions.shape[0]} "
        f"boundary={solver.boundary_positions.shape[0]} "
        f"elapsed_s={elapsed:.3f} step_s={elapsed / steps:.4f}"
    )


if __name__ == "__main__":
    main()
