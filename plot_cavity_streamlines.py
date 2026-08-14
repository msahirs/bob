"""Plot lid-driven-cavity streamlines from a snapshot, coloured by speed.

Streamlines need a gridded field, so particle velocities are carried onto a
regular grid with the simulation's own SPH interpolation -- the 2-D cubic
kernel at the same support radius -- using Shepard normalisation so that
wall-adjacent nodes, which see a truncated neighbourhood, are not biased low.

    python plot_cavity_streamlines.py outputs/lid_driven_cavity/snapshot_00600.npz

Or record a run directory over a span of simulation time (needs ffmpeg):

    python plot_cavity_streamlines.py outputs/lid_driven_cavity \
        --save-video out.mp4 --time-range 195 200 --video-fps 24

The particle diameter is read from the run's config.json when one sits beside
the snapshot; pass --particle-diameter for a snapshot without one.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib


import matplotlib.pyplot as plt
import numpy as np

SPEED_RAMP = plt.get_cmap("turbo")


def cubic_kernel_2d(radius: np.ndarray, support_radius: float) -> np.ndarray:
    """SPlisHSPlasH CubicKernel2D, matching the solver's own kernel.

    Branch-free: boolean-mask assignment costs a gather and a scatter per
    branch, which dominates once this is called on millions of pairs at once.
    """
    q = np.asarray(radius) / support_radius
    normalization = 40.0 / (7.0 * np.pi * support_radius * support_radius)
    near = 6.0 * q**3 - 6.0 * q**2 + 1.0
    far = 2.0 * (1.0 - q) ** 3
    return normalization * np.where(q <= 1.0, np.where(q <= 0.5, near, far), 0.0)


def resolve_particle_diameter(snapshot: Path, override: float | None) -> float:
    if override is not None:
        return override
    config_path = snapshot.parent / "config.json"
    if not config_path.exists():
        raise SystemExit(
            f"no config.json beside {snapshot}; pass --particle-diameter"
        )
    return float(json.loads(config_path.read_text())["particle_diameter"])


def interpolate_velocity(
    positions: np.ndarray,
    velocities: np.ndarray,
    support_radius: float,
    grid: int,
    dtype: np.dtype = np.float64,
    block: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shepard-normalised SPH interpolation onto a regular grid.

    Scatters from particles rather than searching from nodes. The grid is
    regular, so the block of nodes a particle can reach is arithmetic -- no
    spatial index, no per-node Python.

    Two things matter for speed. Weights are summed with bincount, which
    accumulates in double regardless of `dtype`, so float32 weights halve the
    memory traffic for a ~1e-7 difference -- far below plotting resolution. And
    particles are processed in blocks: the whole-array form builds tens of MB
    of temporaries per call, and the allocation churn, not the arithmetic, then
    dominates and refuses to parallelise.
    """
    axis = np.linspace(0.0, 1.0, grid)
    spacing = axis[1] - axis[0]
    # +0.5 covers a particle sitting half a cell away from its nearest node.
    reach = int(np.ceil(support_radius / spacing + 0.5))
    offsets = np.arange(-reach, reach + 1)

    size = grid * grid
    total = np.zeros(size)
    numerator_u = np.zeros(size)
    numerator_v = np.zeros(size)

    for start in range(0, len(positions), block):
        chunk = positions[start : start + block]
        chunk_velocity = velocities[start : start + block]

        ix = np.rint(chunk[:, 0] / spacing).astype(np.intp)[:, None] + offsets
        iy = np.rint(chunk[:, 1] / spacing).astype(np.intp)[:, None] + offsets
        dx = (ix * spacing - chunk[:, 0][:, None]).astype(dtype)
        dy = (iy * spacing - chunk[:, 1][:, None]).astype(dtype)

        weights = cubic_kernel_2d(
            np.sqrt(dx[:, :, None] ** 2 + dy[:, None, :] ** 2), support_radius
        )
        # Blocks overhanging the domain edge contribute nothing.
        weights *= ((ix >= 0) & (ix < grid))[:, :, None]
        weights *= ((iy >= 0) & (iy < grid))[:, None, :]

        flat = (
            np.clip(iy, 0, grid - 1)[:, None, :] * grid
            + np.clip(ix, 0, grid - 1)[:, :, None]
        ).ravel()
        total += np.bincount(flat, weights.ravel(), minlength=size)
        numerator_u += np.bincount(
            flat,
            (weights * chunk_velocity[:, 0].astype(dtype)[:, None, None]).ravel(),
            minlength=size,
        )
        numerator_v += np.bincount(
            flat,
            (weights * chunk_velocity[:, 1].astype(dtype)[:, None, None]).ravel(),
            minlength=size,
        )

    covered = total > 0.0
    u = np.zeros(size)
    v = np.zeros(size)
    u[covered] = numerator_u[covered] / total[covered]
    v[covered] = numerator_v[covered] / total[covered]
    return axis, u.reshape(grid, grid), v.reshape(grid, grid)


def style_axes(ax) -> None:
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1.0))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("x / L", fontsize=9.5)
    ax.set_ylabel("y / L", fontsize=9.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=8.5, length=3)


def new_figure(norm):
    """Figure whose colourbar is driven by `norm`, not by any one frame.

    Building it from a standalone ScalarMappable means the bar survives the
    ax.cla() between video frames, and the scale stays pinned so the colours
    mean the same thing in every frame.
    """
    figure, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    figure.patch.set_facecolor("white")
    ax.set_facecolor("white")
    bar = figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=SPEED_RAMP),
        ax=ax, fraction=0.046, pad=0.03,
    )
    bar.set_label("|u| / U", fontsize=9.5)
    bar.ax.tick_params(labelsize=8.5, length=3)
    bar.outline.set_edgecolor("#d6dbe0")
    return figure, ax


def draw_streamlines(ax, axis, u, v, norm, density) -> None:
    ax.streamplot(
        axis, axis, u, v,
        color=np.hypot(u, v), cmap=SPEED_RAMP, norm=norm,
        density=density, linewidth=1.0, arrowsize=0.75,
    )
    style_axes(ax)


def snapshots_in(target: Path) -> list[Path]:
    if target.is_dir():
        found = sorted(
            (Path(p) for p in glob.glob(str(target / "snapshot_*.npz"))),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        if not found:
            raise SystemExit(f"no snapshot_*.npz in {target}")
        return found
    return [target]


def export_video(target: Path, path: Path, span: tuple[float, float] | None,
                 fps: int, grid: int, density: float, vmax: float,
                 diameter: float | None) -> None:
    """Encode a streamline frame per snapshot within a simulation-time span.

    Frames go to ffmpeg as raw RGB over stdin, so no encoder library is
    needed -- but ffmpeg has to be on PATH.
    """
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH; cannot write video")

    frames = snapshots_in(target)
    # npz members decompress lazily, so this reads only the time array.
    times = np.array([float(np.load(p)["time"]) for p in frames])
    if span is not None:
        keep = (times >= span[0]) & (times <= span[1])
        if not keep.any():
            raise SystemExit(
                f"no frames in t = {span[0]:g}..{span[1]:g}; "
                f"available range is {times[0]:g}..{times[-1]:g}"
            )
        frames = [p for p, k in zip(frames, keep) if k]
        times = times[keep]

    support_radius = 2.0 * resolve_particle_diameter(frames[0], diameter)
    norm = plt.Normalize(0.0, vmax)
    figure, ax = new_figure(norm)

    figure.canvas.draw()
    height, width = np.asarray(figure.canvas.buffer_rgba()).shape[:2]
    width -= width % 2
    height -= height % 2

    print(f"encoding {len(frames)} frames (t = {times[0]:g}..{times[-1]:g}) "
          f"at {width}x{height}, {fps} fps, vmax={vmax:g} -> {path}")
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         str(path)],
        stdin=subprocess.PIPE,
    )
    try:
        for count, frame in enumerate(frames, start=1):
            data = np.load(frame)
            axis, u, v = interpolate_velocity(
                np.asarray(data["positions"])[:, :2],
                np.asarray(data["velocities"])[:, :2],
                support_radius, grid,
            )
            ax.cla()
            draw_streamlines(ax, axis, u, v, norm, density)
            figure.canvas.draw()
            image = np.asarray(figure.canvas.buffer_rgba())[:height, :width, :3]
            encoder.stdin.write(np.ascontiguousarray(image).tobytes())
            if count % 25 == 0:
                print(f"  {count}/{len(frames)}", flush=True)
    finally:
        encoder.stdin.close()
        encoder.wait()
    plt.close(figure)
    if encoder.returncode != 0:
        raise SystemExit(f"ffmpeg exited with {encoder.returncode}")
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path,
                        help="a snapshot .npz, or a run directory when "
                             "recording video")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--particle-diameter", type=float)
    parser.add_argument("--grid", type=int, default=250)
    parser.add_argument("--density", type=float, default=5)
    parser.add_argument("--reynolds", default="1000")
    parser.add_argument("--lid-speed", type=float, default=1.0)
    parser.add_argument("--save-video", type=Path, metavar="PATH",
                        help="encode one frame per snapshot instead of a PNG")
    parser.add_argument("--time-range", type=float, nargs=2,
                        metavar=("START", "STOP"),
                        help="simulation-time span to record")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--vmax", type=float,
                        help="top of the colour scale (video default: lid "
                             "speed, so colours are comparable across frames)")
    arguments = parser.parse_args()

    if arguments.save_video:
        export_video(
            arguments.snapshot, arguments.save_video, arguments.time_range,
            arguments.video_fps, arguments.grid, arguments.density,
            arguments.vmax if arguments.vmax else arguments.lid_speed,
            arguments.particle_diameter,
        )
        return

    diameter = resolve_particle_diameter(arguments.snapshot, arguments.particle_diameter)
    support_radius = 2.0 * diameter

    data = np.load(arguments.snapshot)
    positions = np.asarray(data["positions"])[:, :2]
    velocities = np.asarray(data["velocities"])[:, :2]
    time = float(data["time"])

    axis, u, v = interpolate_velocity(
        positions, velocities, support_radius, arguments.grid
    )
    speed = np.hypot(u, v)

    figure, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    figure.patch.set_facecolor("white")
    ax.set_facecolor("white")

    stream = ax.streamplot(
        axis, axis, u, v,
        color=speed, cmap=SPEED_RAMP, norm=plt.Normalize(0.0, speed.max()),
        density=arguments.density, linewidth=1.0, arrowsize=0.75,
    )

    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1.0))
    # The lid is the only wall with prescribed motion.

    bar = figure.colorbar(stream.lines, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("|u| / U", fontsize=9.5)
    bar.ax.tick_params(labelsize=8.5, length=3)
    bar.outline.set_edgecolor("#d6dbe0")

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("x / L", fontsize=9.5)
    ax.set_ylabel("y / L", fontsize=9.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=8.5, length=3)


    output = arguments.output or arguments.snapshot.with_name(
        f"streamlines_{arguments.snapshot.stem}.png"
    )
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    print(f"wrote {output}  (speed max {speed.max():.4f}, t={time:g})")


if __name__ == "__main__":
    main()
