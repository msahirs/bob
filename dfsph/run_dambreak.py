from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from dfsph.runtime import DamBreakConfig, SimulationState
    from dfsph.solver import DFSPHSolver
else:
    from .runtime import DamBreakConfig, SimulationState
    from .solver import DFSPHSolver


def configure_axes(ax: plt.Axes, config: DamBreakConfig) -> None:
    ax.set_xlim(config.domain_min[0], config.domain_max[0])
    ax.set_ylim(config.domain_min[2], config.domain_max[2])
    ax.set_zlim(config.domain_min[1], config.domain_max[1])
    ax.set_box_aspect(
        (
            config.domain_max[0] - config.domain_min[0],
            config.domain_max[2] - config.domain_min[2],
            config.domain_max[1] - config.domain_min[1],
        )
    )
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y")
    ax.view_init(elev=18.0, azim=-120.0)


def save_frame(output_dir: Path, state_positions: np.ndarray, step: int, config: DamBreakConfig) -> None:
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    configure_axes(ax, config)
    ax.scatter(
        state_positions[:, 0],
        state_positions[:, 2],
        state_positions[:, 1],
        s=10,
        c=state_positions[:, 1],
        cmap="viridis",
        depthshade=False,
    )
    ax.set_title(f"DFSPH Dam Break Step {step}")
    fig.tight_layout()
    fig.savefig(output_dir / f"frame_{step:05d}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a 3D DFSPH dam break.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="outputs/dambreak")
    args = parser.parse_args()

    config = DamBreakConfig(output_dir=args.output_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    solver = DFSPHSolver(config)
    states = solver.run(args.steps, save_every=args.save_every, log_every=args.log_every)

    np.savez(
        output_dir / "final_state.npz",
        positions=solver.positions,
        velocities=solver.velocities,
        densities=solver.densities,
        boundary_positions=solver.boundary_positions,
        boundary_volumes=solver.boundary_volumes,
    )

    for state in states:
        save_frame(output_dir, state.positions, state.step, config)

    print(
        f"steps={args.steps} particles={solver.positions.shape[0]} "
        f"boundary={solver.boundary_positions.shape[0]} "
        f"pressure_iters={solver.last_step_stats.get('pressure_iterations', 0):.0f} "
        f"div_iters={solver.last_step_stats.get('divergence_iterations', 0):.0f} "
        f"max_velocity={solver.last_step_stats.get('max_velocity', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
