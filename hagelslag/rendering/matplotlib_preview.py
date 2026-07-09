"""Quick matplotlib scatter-plot preview video of a saved simulation run.

Not the high-quality offline renderer (see rendering/dataset.py + VTK for
that) -- this is a fast 3D scatter animation for a quick look at the sim,
colored by velocity magnitude.

Run:
    .venv/bin/python -m hagelslag.rendering.matplotlib_preview \
        --input-dir outputs/dam_break_full --output outputs/dam_break_full/preview.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)


def _load_domain(input_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    config = json.loads((input_dir / "config.json").read_text())
    return (
        np.asarray(config["domain_min"], dtype=np.float32),
        np.asarray(config["domain_max"], dtype=np.float32),
    )


def _draw_box(ax, box_min: np.ndarray, box_max: np.ndarray) -> None:
    corners = np.array([[x, y, z] for x in (box_min[0], box_max[0])
                         for y in (box_min[1], box_max[1])
                         for z in (box_min[2], box_max[2])])
    edges = [
        (0, 1), (0, 2), (0, 4), (3, 1), (3, 2), (3, 7),
        (5, 1), (5, 4), (5, 7), (6, 2), (6, 4), (6, 7),
    ]
    for a, b in edges:
        ax.plot(*zip(corners[a], corners[b]), color="black", linewidth=0.8, alpha=0.6)


def render(
    input_dir: Path,
    output: Path,
    stride: int,
    point_stride: int,
    fps: int,
    point_size: float,
    elev: float,
    azim: float,
) -> None:
    domain_min, domain_max = _load_domain(input_dir)
    snapshot_paths = sorted(input_dir.glob("snapshot_*.npz"))[::stride]
    if not snapshot_paths:
        raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(domain_min[0], domain_max[0])
    ax.set_ylim(domain_min[1], domain_max[1])
    ax.set_zlim(domain_min[2], domain_max[2])
    ax.set_box_aspect(tuple(domain_max - domain_min))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    _draw_box(ax, domain_min, domain_max)

    with np.load(snapshot_paths[0]) as data:
        pos0 = data["positions"][::point_stride]
        vel0 = data["velocities"][::point_stride]
    speed0 = np.linalg.norm(vel0, axis=1)

    scatter = ax.scatter(
        pos0[:, 0], pos0[:, 1], pos0[:, 2],
        c=speed0, cmap="viridis", vmin=0.0, vmax=8.0, s=point_size, linewidths=0,
    )
    fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1, label="speed (m/s)")
    title = ax.set_title("")

    writer = FFMpegWriter(fps=fps, bitrate=4000)
    output.parent.mkdir(parents=True, exist_ok=True)

    with writer.saving(fig, str(output), dpi=150):
        for i, path in enumerate(snapshot_paths):
            with np.load(path) as data:
                pos = data["positions"][::point_stride]
                vel = data["velocities"][::point_stride]
                step = int(data["step"])
                t = float(data["time"])
            speed = np.linalg.norm(vel, axis=1)

            scatter._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
            scatter.set_array(speed)
            title.set_text(f"step {step}  t={t:.3f}s")

            writer.grab_frame()
            if (i + 1) % 25 == 0 or i == len(snapshot_paths) - 1:
                print(f"rendered {i + 1}/{len(snapshot_paths)} frames", flush=True)

    plt.close(fig)
    print(f"wrote {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Matplotlib scatter preview video of a saved sim run.")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default=None, help="Defaults to <input-dir>/preview.mp4")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth saved snapshot (frame stride).")
    parser.add_argument("--point-stride", type=int, default=1, help="Plot every Nth particle (1 = all particles).")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output = Path(args.output) if args.output else input_dir / "preview.mp4"
    render(
        input_dir=input_dir,
        output=output,
        stride=args.stride,
        point_stride=args.point_stride,
        fps=args.fps,
        point_size=args.point_size,
        elev=args.elev,
        azim=args.azim,
    )


if __name__ == "__main__":
    main()
