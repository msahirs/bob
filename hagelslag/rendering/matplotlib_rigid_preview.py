"""Matplotlib preview for saved rigid-body trajectories.

Run:
    .venv/bin/python -m hagelslag.rendering.matplotlib_rigid_preview \
        --input-dir outputs/rigid_blocks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


_BOX_EDGES = (
    (0, 1), (0, 2), (0, 4), (3, 1), (3, 2), (3, 7),
    (5, 1), (5, 4), (5, 7), (6, 2), (6, 4), (6, 7),
)
_BOX_FACES = (
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
)


def _corners(center: np.ndarray, rotation: np.ndarray, size: np.ndarray) -> np.ndarray:
    half = 0.5 * size
    local = np.asarray(
        [[x, y, z] for x in (-half[0], half[0])
         for y in (-half[1], half[1])
         for z in (-half[2], half[2])],
        dtype=np.float32,
    )
    return local @ rotation.T + center


def _faces(corners: np.ndarray) -> list[np.ndarray]:
    return [corners[np.asarray(face)] for face in _BOX_FACES]


def _domain_corners(domain_min: np.ndarray, domain_max: np.ndarray) -> np.ndarray:
    return np.asarray(
        [[x, y, z] for x in (domain_min[0], domain_max[0])
         for y in (domain_min[1], domain_max[1])
         for z in (domain_min[2], domain_max[2])],
        dtype=np.float32,
    )


def _setup_axes(domain_min: np.ndarray, domain_max: np.ndarray, elev: float, azim: float):
    fig = plt.figure(figsize=(10.5, 8.0), facecolor="#f4f6f8")
    ax = fig.add_subplot(111, projection="3d", facecolor="#f4f6f8")
    ax.view_init(elev=elev, azim=azim, vertical_axis="y")
    ax.set_xlim(float(domain_min[0]), float(domain_max[0]))
    ax.set_ylim(float(domain_min[1]), float(domain_max[1]))
    ax.set_zlim(float(domain_min[2]), float(domain_max[2]))
    ax.set_box_aspect(tuple(domain_max - domain_min))
    ax.set_xlabel("x (m)", labelpad=10)
    ax.set_ylabel("height y (m)", labelpad=10)
    ax.set_zlabel("z (m)", labelpad=10)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0.0)

    # Matplotlib depth-sorts translucent surfaces as a whole, which can draw a
    # floor in front of low bodies. A line grid communicates the contact plane
    # without ever occluding the blocks.
    floor_y = float(domain_min[1])
    for x_value in np.linspace(domain_min[0], domain_max[0], 9):
        ax.plot(
            (x_value, x_value),
            (floor_y, floor_y),
            (domain_min[2], domain_max[2]),
            color="#b9c4cc",
            linewidth=0.55,
            alpha=0.45,
            zorder=0,
        )
    for z_value in np.linspace(domain_min[2], domain_max[2], 7):
        ax.plot(
            (domain_min[0], domain_max[0]),
            (floor_y, floor_y),
            (z_value, z_value),
            color="#b9c4cc",
            linewidth=0.55,
            alpha=0.45,
            zorder=0,
        )

    domain = _domain_corners(domain_min, domain_max)
    for first, second in _BOX_EDGES:
        ax.plot(
            *zip(domain[first], domain[second]),
            color="#60717f",
            linewidth=0.9,
            alpha=0.42,
            zorder=1,
        )
    return fig, ax


def _add_blocks(
    ax,
    positions: np.ndarray,
    rotations: np.ndarray,
    size: np.ndarray,
) -> list[Poly3DCollection]:
    colors = plt.get_cmap("turbo")(np.linspace(0.08, 0.9, positions.shape[0]))
    artists: list[Poly3DCollection] = []
    for index, (center, rotation) in enumerate(zip(positions, rotations, strict=True)):
        color = to_rgba(colors[index], alpha=1.0)
        artist = Poly3DCollection(
            _faces(_corners(center, rotation, size)),
            facecolors=color,
            edgecolors="#17232c",
            linewidths=0.8,
            alpha=1.0,
        )
        ax.add_collection3d(artist)
        artists.append(artist)
    return artists


def _update_blocks(
    artists: list[Poly3DCollection],
    positions: np.ndarray,
    rotations: np.ndarray,
    size: np.ndarray,
) -> None:
    for artist, center, rotation in zip(artists, positions, rotations, strict=True):
        artist.set_verts(_faces(_corners(center, rotation, size)))


def _load(input_dir: Path) -> tuple[np.ndarray, ...]:
    config = json.loads((input_dir / "config.json").read_text())
    with np.load(input_dir / "rigid_trajectory.npz") as data:
        times = np.asarray(data["times"], dtype=np.float64)
        positions = np.asarray(data["positions"], dtype=np.float32)
        rotations = np.asarray(data["rotations"], dtype=np.float32)
        size = np.asarray(data["size"], dtype=np.float32)
    return (
        np.asarray(config["domain_min"], dtype=np.float32),
        np.asarray(config["domain_max"], dtype=np.float32),
        times,
        positions,
        rotations,
        size,
    )


def _title(body_count: int, time_value: float) -> str:
    noun = "cube" if body_count == 1 else "cubes"
    return f"t = {time_value:.3f} s"


def render_frame(
    input_dir: Path,
    output: Path,
    *,
    frame: int,
    elev: float,
    azim: float,
) -> None:
    domain_min, domain_max, times, positions, rotations, size = _load(input_dir)
    frame = frame % len(times)
    fig, ax = _setup_axes(domain_min, domain_max, elev, azim)
    _add_blocks(ax, positions[frame], rotations[frame], size)
    ax.set_title(
        _title(positions.shape[1], times[frame]),
        fontsize=15,
        pad=18,
        color="#000000",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {output}", flush=True)


def render_video(
    input_dir: Path,
    output: Path,
    *,
    fps: int,
    elev: float,
    azim: float,
) -> None:
    domain_min, domain_max, times, positions, rotations, size = _load(input_dir)
    fig, ax = _setup_axes(domain_min, domain_max, elev, azim)
    artists = _add_blocks(ax, positions[0], rotations[0], size)
    title = ax.set_title("", fontsize=15, pad=18, color="#17232c")

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, bitrate=5000, metadata={"title": "Rigid-body contact simulation"})
    with writer.saving(fig, str(output), dpi=120):
        for frame, time_value in enumerate(times):
            _update_blocks(artists, positions[frame], rotations[frame], size)
            title.set_text(_title(positions.shape[1], time_value))
            writer.grab_frame(facecolor=fig.get_facecolor())
            if (frame + 1) % 10 == 0 or frame + 1 == len(times):
                print(f"rendered {frame + 1}/{len(times)} frames", flush=True)
    plt.close(fig)
    print(f"wrote {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Matplotlib preview of a rigid-body trajectory.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--elev", type=float, default=19.0)
    parser.add_argument("--azim", type=float, default=-57.0)
    parser.add_argument("--last-only", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if args.last_only:
        output = Path(args.output) if args.output else input_dir / "rigid_preview_last.png"
        render_frame(input_dir, output, frame=-1, elev=args.elev, azim=args.azim)
    else:
        output = Path(args.output) if args.output else input_dir / "rigid_preview.mp4"
        render_video(input_dir, output, fps=args.fps, elev=args.elev, azim=args.azim)


if __name__ == "__main__":
    main()
