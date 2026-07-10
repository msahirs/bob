from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import vtk


@dataclass(slots=True)
class CameraState:
    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    view_up: tuple[float, float, float]
    clipping_range: tuple[float, float]

    @classmethod
    def from_json(cls, path: Path) -> "CameraState":
        data = json.loads(path.read_text())
        return cls(
            position=tuple(float(v) for v in data["position"]),
            focal_point=tuple(float(v) for v in data["focal_point"]),
            view_up=tuple(float(v) for v in data["view_up"]),
            clipping_range=tuple(float(v) for v in data["clipping_range"]),
        )

    @classmethod
    def from_vtk_camera(cls, camera: vtk.vtkCamera) -> "CameraState":
        return cls(
            position=tuple(float(v) for v in camera.GetPosition()),
            focal_point=tuple(float(v) for v in camera.GetFocalPoint()),
            view_up=tuple(float(v) for v in camera.GetViewUp()),
            clipping_range=tuple(float(v) for v in camera.GetClippingRange()),
        )

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "position": list(self.position),
                    "focal_point": list(self.focal_point),
                    "view_up": list(self.view_up),
                    "clipping_range": list(self.clipping_range),
                },
                indent=2,
            )
        )


@dataclass(slots=True)
class FluidConfig:
    domain_min: np.ndarray
    domain_max: np.ndarray
    gravity: np.ndarray
    dt: float
    particle_diameter: float
    support_radius: float
    density0: float

    @property
    def particle_radius(self) -> float:
        return 0.5 * self.particle_diameter

    @classmethod
    def from_json(cls, path: Path) -> "FluidConfig":
        data = json.loads(path.read_text())
        return cls(
            domain_min=np.asarray(data["domain_min"], dtype=np.float32),
            domain_max=np.asarray(data["domain_max"], dtype=np.float32),
            gravity=np.asarray(data["gravity"], dtype=np.float32),
            dt=float(data["dt"]),
            particle_diameter=float(data["particle_diameter"]),
            support_radius=float(data["support_radius"]),
            density0=float(data.get("density0", 1000.0)),
        )


@dataclass(slots=True)
class FluidFrame:
    step: int
    time: float
    positions: np.ndarray
    velocities: np.ndarray
    densities: np.ndarray
    pressure: np.ndarray | None = None


def _load_pressure(data) -> np.ndarray | None:
    # Older snapshots (saved before pressure was recorded) have no "pressure"
    # key -- treat that as absent rather than an error.
    if "pressure" not in data:
        return None
    return data["pressure"].astype(np.float32)


def load_frames(input_dir: Path, stride: int, max_frames: int) -> list[FluidFrame]:
    snapshot_paths = sorted(input_dir.glob("snapshot_*.npz"))
    if stride > 1:
        snapshot_paths = snapshot_paths[::stride]
    if max_frames > 0:
        snapshot_paths = snapshot_paths[:max_frames]
    if not snapshot_paths:
        raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")
    frames: list[FluidFrame] = []
    for path in snapshot_paths:
        with np.load(path) as data:
            positions = data["positions"].astype(np.float32)
            frames.append(
                FluidFrame(
                    step=int(data["step"]),
                    time=float(data["time"]),
                    positions=positions,
                    velocities=data["velocities"].astype(np.float32),
                    densities=data["densities"].astype(np.float32),
                    pressure=_load_pressure(data),
                )
            )
    return frames


def load_frame_by_step(input_dir: Path, step: int) -> FluidFrame:
    path = input_dir / f"snapshot_{step:05d}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Snapshot not found: {path}")
    with np.load(path) as data:
        positions = data["positions"].astype(np.float32)
        return FluidFrame(
            step=int(data["step"]),
            time=float(data["time"]),
            positions=positions,
            velocities=data["velocities"].astype(np.float32),
            densities=data["densities"].astype(np.float32),
            pressure=_load_pressure(data),
        )


def load_frames_until_step(input_dir: Path, step: int) -> list[FluidFrame]:
    snapshot_paths = sorted(path for path in input_dir.glob("snapshot_*.npz") if int(path.stem.split("_")[1]) <= step)
    if not snapshot_paths:
        raise FileNotFoundError(f"No snapshots found up to step {step} in {input_dir}")
    frames: list[FluidFrame] = []
    for path in snapshot_paths:
        with np.load(path) as data:
            positions = data["positions"].astype(np.float32)
            frames.append(
                FluidFrame(
                    step=int(data["step"]),
                    time=float(data["time"]),
                    positions=positions,
                    velocities=data["velocities"].astype(np.float32),
                    densities=data["densities"].astype(np.float32),
                    pressure=_load_pressure(data),
                )
            )
    if frames[-1].step != step:
        raise FileNotFoundError(f"Snapshot step {step} not found in {input_dir}")
    return frames
