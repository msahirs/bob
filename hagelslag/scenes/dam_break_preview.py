"""Quick 3D dam-break preview: default-config run with per-frame PNG output.

For the full-resolution, configurable dam-break research pipeline (streamed
npz snapshots, optional floating cube), see dam_break_full.py instead.

Run:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 python -m hagelslag.scenes.dam_break_preview
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..runtime.config import DamBreakConfig
from ..sim import Simulation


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
    ax.set_title(f"Hagelslag Dam Break Step {step}")
    fig.tight_layout()
    fig.savefig(output_dir / f"frame_{step:05d}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a 3D DFSPH dam break with Hagelslag.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="outputs/dambreak")
    args = parser.parse_args()

    config = DamBreakConfig(output_dir=args.output_dir)
    sim = Simulation(config)
    states = sim.run(args.steps, save_every=args.save_every, log_every=args.log_every)
    output_dir = sim.write_output_bundle(snapshots=states)

    for state in states:
        save_frame(output_dir, state.positions, state.step, config)

    time_step = sim.time_step
    print(
        f"steps={args.steps} particles={time_step.positions.shape[0]} "
        f"boundary={time_step.boundary_positions.shape[0]} "
        f"pressure_iters={time_step.last_step_stats.get('pressure_iterations', 0):.0f} "
        f"div_iters={time_step.last_step_stats.get('divergence_iterations', 0):.0f} "
        f"max_velocity={time_step.last_step_stats.get('max_velocity', 0.0):.4f}"
    )


if __name__ == "__main__":
    main()
