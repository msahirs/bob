from __future__ import annotations

"""Generate physically classified whitewater with SPlisHSPlasH FoamGenerator.

The simulation stores NPZ snapshots, whereas FoamGenerator consumes Partio.
This script converts a uniformly sampled NPZ sequence to Partio with the native
RawToPartio helper, then runs FoamGenerator once over the whole sequence.  The
generator's automatic analysis pass is deliberately kept enabled: it calibrates
the trapped-air, wave-crest, and vorticity potentials from this simulation.
"""

import argparse
import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np

from hagelslag.rendering import FluidConfig, load_frames_from_paths

_RAW_MAGIC = b"SPHRAW01"
_RAW_VERSION = 1


def _snapshot_paths(input_dir: Path) -> list[Path]:
    paths = sorted(input_dir.glob("snapshot_*.npz"))
    if paths:
        return paths
    paths = sorted((input_dir / "data").glob("snapshot_*.npz"))
    if paths:
        return paths
    raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")


def _default_splishsplash_root() -> Path:
    return Path(__file__).resolve().parents[1] / "SPlisHSPlasH"


def _write_raw_particles(path: Path, positions: np.ndarray, velocities: np.ndarray) -> None:
    positions = np.ascontiguousarray(positions, dtype="<f4")
    velocities = np.ascontiguousarray(velocities, dtype="<f4")
    if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Positions and velocities must both have shape (N, 3).")
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise ValueError("Snapshot contains non-finite particle data.")
    with path.open("wb") as raw_file:
        raw_file.write(struct.pack("<8sIQ", _RAW_MAGIC, _RAW_VERSION, positions.shape[0]))
        raw_file.write(positions.tobytes(order="C"))
        raw_file.write(velocities.tobytes(order="C"))


def _run(command: list[str], *, announce: bool = True) -> None:
    if announce:
        print("$", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare SPlisHSPlasH FoamGenerator whitewater from NPZ snapshots.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--splishsplash-root", type=Path, default=_default_splishsplash_root())
    parser.add_argument("--raw-to-partio", type=Path, default=None)
    parser.add_argument("--foam-generator", type=Path, default=None)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=2,
        help="Snapshot spacing for FoamGenerator. The default turns 100 Hz snapshots into the documented 50 fps sequence.",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Limit the sequence only for a short pipeline validation run.")
    parser.add_argument("--foam-scale", type=float, default=1000.0)
    parser.add_argument(
        "--type-hysteresis",
        type=int,
        default=2,
        help="Neighbor-count margin used by FoamGenerator to keep type changes temporally stable.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume a previously interrupted Partio conversion pass.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frame_stride <= 0:
        raise ValueError("--frame-stride must be positive.")
    if args.foam_scale <= 0.0:
        raise ValueError("--foam-scale must be positive.")
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative.")
    if args.type_hysteresis < 0:
        raise ValueError("--type-hysteresis cannot be negative.")

    input_dir = args.input_dir.resolve()
    config = FluidConfig.from_json(input_dir / "config.json")
    source_paths = _snapshot_paths(input_dir)[:: args.frame_stride]
    if args.max_frames:
        source_paths = source_paths[: args.max_frames]
    frames = load_frames_from_paths(source_paths)
    if len(frames) < 2:
        raise ValueError("FoamGenerator requires at least two uniformly spaced frames.")
    time_steps = np.diff(np.asarray([frame.time for frame in frames], dtype=np.float64))
    frame_dt = float(time_steps[0])
    if frame_dt <= 0.0 or not np.allclose(time_steps, frame_dt, rtol=1.0e-5, atol=1.0e-8):
        raise ValueError("Selected snapshots are not uniformly time-spaced.")

    splishsplash_root = args.splishsplash_root.resolve()
    raw_to_partio = (args.raw_to_partio or splishsplash_root / "bin" / "RawToPartio.exe").resolve()
    foam_generator = (args.foam_generator or splishsplash_root / "bin" / "FoamGenerator.exe").resolve()
    for executable in (raw_to_partio, foam_generator):
        if not executable.is_file():
            raise FileNotFoundError(f"Required executable is missing: {executable}")

    output_dir = (args.output_dir or input_dir / "splishsplash_foam").resolve()
    source_dir = output_dir / "fluid_partio"
    whitewater_dir = output_dir / "whitewater"
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output_dir}")
        if not source_dir.is_dir() or not whitewater_dir.is_dir():
            raise ValueError("Cannot resume: the existing output does not have the expected Partio and whitewater directories.")
    else:
        source_dir.mkdir(parents=True)
        whitewater_dir.mkdir(parents=True)

    print(f"Converting {len(frames)} snapshots at {1.0 / frame_dt:.1f} fps to Partio...", flush=True)
    for index, frame in enumerate(frames, start=1):
        raw_path = source_dir / f"fluid_{index:05d}.sphraw"
        partio_path = source_dir / f"fluid_{index:05d}.bgeo"
        if args.resume and partio_path.is_file():
            continue
        _write_raw_particles(raw_path, frame.positions, frame.velocities)
        _run([str(raw_to_partio), str(raw_path), str(partio_path), repr(config.particle_radius)], announce=False)
        raw_path.unlink()
        if index == 1 or index % 20 == 0 or index == len(frames):
            print(f"Partio frames: {index}/{len(frames)}", flush=True)

    bounds = [*config.domain_min.tolist(), *config.domain_max.tolist()]
    _run(
        [
            str(foam_generator),
            "--input",
            str(source_dir / "fluid_#####.bgeo"),
            "--output",
            str(whitewater_dir / "whitewater_#####.vtk"),
            "--startframe",
            "1",
            "--endframe",
            str(len(frames)),
            "--radius",
            repr(config.particle_radius),
            "--timestepsize",
            repr(frame_dt),
            "--foamscale",
            repr(args.foam_scale),
            "--splittypes",
            "--typehysteresis",
            str(args.type_hysteresis),
            "--bbsize",
            ",".join(repr(value) for value in bounds),
            "--bbtype",
            "kill",
        ]
    )

    (output_dir / "frame_map.json").write_text(
        json.dumps(
            {
                "generator": "SPlisHSPlasH FoamGenerator",
                "frame_dt": frame_dt,
                "particle_radius": config.particle_radius,
                "type_hysteresis": args.type_hysteresis,
                "frames": [{"generator_frame": index, "simulation_step": frame.step, "time": frame.time} for index, frame in enumerate(frames, start=1)],
            },
            indent=2,
        )
    )
    print(f"Whitewater written to {whitewater_dir}", flush=True)


if __name__ == "__main__":
    main()
