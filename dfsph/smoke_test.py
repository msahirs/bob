from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from dfsph.runtime import DamBreakConfig
    from dfsph.solver import DFSPHSolver
else:
    from .runtime import DamBreakConfig
    from .solver import DFSPHSolver


def main() -> None:
    config = DamBreakConfig(
        domain_max=(0.6, 0.45, 0.45),
        fluid_max=(0.24, 0.32, 0.28),
        particle_diameter=0.05,
        support_radius=0.1,
        dt=0.001,
        max_pressure_iterations=16,
        max_divergence_iterations=16,
        output_dir="outputs/smoke",
    )
    solver = DFSPHSolver(config)
    solver.run(steps=5)
    assert np.isfinite(solver.positions).all()
    assert np.isfinite(solver.velocities).all()
    assert np.isfinite(solver.densities).all()
    print(
        f"ok particles={solver.positions.shape[0]} "
        f"boundary={solver.boundary_positions.shape[0]} "
        f"rho=[{solver.densities.min():.2f}, {solver.densities.max():.2f}]"
    )


if __name__ == "__main__":
    main()
