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

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from mpl_toolkits.mplot3d.art3d import Line3DCollection

_BOX_EDGES = [
    (0, 1), (0, 2), (0, 4), (3, 1), (3, 2), (3, 7),
    (5, 1), (5, 4), (5, 7), (6, 2), (6, 4), (6, 7),
]


def _load_domain(input_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    config = json.loads((input_dir / "config.json").read_text())
    return (
        np.asarray(config["domain_min"], dtype=np.float32),
        np.asarray(config["domain_max"], dtype=np.float32),
    )


def _load_cube_size(input_dir: Path) -> np.ndarray | None:
    config = json.loads((input_dir / "config.json").read_text())
    rigid_bodies = config.get("rigid_bodies") or ()
    if not rigid_bodies:
        return None
    return np.asarray(rigid_bodies[0]["geometry"]["size"], dtype=np.float32)


def _box_corners(box_min: np.ndarray, box_max: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z] for x in (box_min[0], box_max[0])
                      for y in (box_min[1], box_max[1])
                      for z in (box_min[2], box_max[2])])


def _draw_box(ax, box_min: np.ndarray, box_max: np.ndarray) -> None:
    corners = _box_corners(box_min, box_max)
    for a, b in _BOX_EDGES:
        ax.plot(*zip(corners[a], corners[b]), color="black", linewidth=0.8, alpha=0.6)


def _cube_corners(center: np.ndarray, rotation: np.ndarray, size: np.ndarray) -> np.ndarray:
    half = size / 2.0
    local = np.array([[x, y, z] for x in (-half[0], half[0])
                       for y in (-half[1], half[1])
                       for z in (-half[2], half[2])])
    return local @ rotation.T + center


def _make_cube_lines(ax, center: np.ndarray, rotation: np.ndarray, size: np.ndarray) -> Line3DCollection:
    corners = _cube_corners(center, rotation, size)
    segments = [(corners[a], corners[b]) for a, b in _BOX_EDGES]
    lines = Line3DCollection(segments, colors="red", linewidths=1.5)
    ax.add_collection3d(lines)
    return lines


def _update_cube_lines(lines: Line3DCollection, center: np.ndarray, rotation: np.ndarray, size: np.ndarray) -> None:
    corners = _cube_corners(center, rotation, size)
    segments = [(corners[a], corners[b]) for a, b in _BOX_EDGES]
    lines.set_segments(segments)


def _setup_axes(domain_min: np.ndarray, domain_max: np.ndarray, elev: float, azim: float):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(domain_min[0], domain_max[0])
    ax.set_ylim(domain_min[1], domain_max[1])
    ax.set_zlim(domain_min[2], domain_max[2])
    # Gravity is along -y in this sim, so y is "up" -- render with x-z as the
    # ground plane instead of matplotlib's default z-up view. view_init must
    # run before set_box_aspect: set_box_aspect rolls the (x,y,z) aspect
    # tuple using the axes' *current* vertical_axis, so calling it first (with
    # the still-default vertical_axis="z") silently mis-scales two axes.
    ax.view_init(elev=elev, azim=azim, vertical_axis="y")
    ax.set_box_aspect(tuple(domain_max - domain_min))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    _draw_box(ax, domain_min, domain_max)
    return fig, ax


def render_single_frame(
    input_dir: Path,
    output: Path,
    snapshot_path: Path,
    point_stride: int,
    point_size: float,
    elev: float,
    azim: float,
) -> None:
    domain_min, domain_max = _load_domain(input_dir)
    cube_size = _load_cube_size(input_dir)
    fig, ax = _setup_axes(domain_min, domain_max, elev, azim)

    cube_center: np.ndarray | None = None
    cube_rotation: np.ndarray | None = None
    with np.load(snapshot_path) as data:
        pos = data["positions"][::point_stride]
        vel = data["velocities"][::point_stride]
        step = int(data["step"])
        t = float(data["time"])
        if cube_size is not None:
            cube_center = data["cube_position"]
            cube_rotation = data["cube_rotation"]
    speed = np.linalg.norm(vel, axis=1)

    scatter = ax.scatter(
        pos[:, 0], pos[:, 1], pos[:, 2],
        c=speed, cmap="viridis", vmin=0.0, vmax=8.0, s=point_size, linewidths=0,
    )
    fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1, label="speed (m/s)")
    if cube_size is not None and cube_center is not None and cube_rotation is not None:
        _make_cube_lines(ax, cube_center, cube_rotation, cube_size)
    ax.set_title(f"step {step}  t={t:.3f}s")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote {output}", flush=True)


def render(
    input_dir: Path,
    output: Path,
    stride: int,
    point_stride: int,
    fps: int,
    point_size: float,
    elev: float,
    azim: float,
    max_step: int | None = None,
) -> None:
    domain_min, domain_max = _load_domain(input_dir)
    cube_size = _load_cube_size(input_dir)
    snapshot_paths = sorted(
        path for path in input_dir.glob("snapshot_*.npz")
        if max_step is None or int(path.stem.split("_")[1]) <= max_step
    )[::stride]
    if not snapshot_paths:
        raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")

    fig, ax = _setup_axes(domain_min, domain_max, elev, azim)

    with np.load(snapshot_paths[0]) as data:
        pos0 = data["positions"][::point_stride]
        vel0 = data["velocities"][::point_stride]
        cube_center0 = data["cube_position"] if cube_size is not None else None
        cube_rotation0 = data["cube_rotation"] if cube_size is not None else None
    speed0 = np.linalg.norm(vel0, axis=1)

    scatter = ax.scatter(
        pos0[:, 0], pos0[:, 1], pos0[:, 2],
        c=speed0, cmap="viridis", vmin=0.0, vmax=8.0, s=point_size, linewidths=0,
    )
    fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1, label="speed (m/s)")
    title = ax.set_title("")

    cube_lines = None
    cube_size_arr: np.ndarray = np.zeros(3, dtype=np.float32)
    if cube_size is not None and cube_center0 is not None and cube_rotation0 is not None:
        cube_size_arr = cube_size
        cube_lines = _make_cube_lines(ax, cube_center0, cube_rotation0, cube_size_arr)

    writer = FFMpegWriter(fps=fps, bitrate=4000)
    output.parent.mkdir(parents=True, exist_ok=True)

    with writer.saving(fig, str(output), dpi=100):
        for i, path in enumerate(snapshot_paths):
            with np.load(path) as data:
                pos = data["positions"][::point_stride]
                vel = data["velocities"][::point_stride]
                step = int(data["step"])
                t = float(data["time"])
                if cube_lines is not None:
                    _update_cube_lines(cube_lines, data["cube_position"], data["cube_rotation"], cube_size_arr)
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
    parser.add_argument("--point-size", type=float, default=3.0)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--max-step", type=int, default=None, help="Render only snapshots up to and including this step.")
    parser.add_argument(
        "--last-only", action="store_true",
        help="Render a single PNG of the last snapshot only (orientation/framing check).",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    if args.last_only:
        snapshot_paths = sorted(input_dir.glob("snapshot_*.npz"))
        if not snapshot_paths:
            raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")
        output = Path(args.output) if args.output else input_dir / "preview_last_frame.png"
        render_single_frame(
            input_dir=input_dir,
            output=output,
            snapshot_path=snapshot_paths[-1],
            point_stride=args.point_stride,
            point_size=args.point_size,
            elev=args.elev,
            azim=args.azim,
        )
        return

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
        max_step=args.max_step,
    )


if __name__ == "__main__":
    main()
