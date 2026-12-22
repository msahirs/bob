from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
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
    particle_diameter: float
    support_radius: float
    density0: float

    @property
    def particle_radius(self) -> float:
        return 0.5 * self.particle_diameter

    @classmethod
    def from_json(cls, path: Path) -> "FluidConfig":
        data = json.loads(path.read_text())
        particle_diameter = float(data["particle_diameter"])
        return cls(
            domain_min=np.asarray(data["domain_min"], dtype=np.float32),
            domain_max=np.asarray(data["domain_max"], dtype=np.float32),
            # grid_on_incline writes only the bounds and the diameter.
            gravity=np.asarray(data.get("gravity", (0.0, -9.81, 0.0)), dtype=np.float32),
            particle_diameter=particle_diameter,
            # null means the solver's own default of two diameters.
            support_radius=float(data.get("support_radius") or 2.0 * particle_diameter),
            density0=float(data.get("density0", 1000.0)),
        )


@dataclass(slots=True)
class FluidFrame:
    step: int
    time: float
    positions: np.ndarray
    # Absent when loaded by load_frame_positions.
    velocities: np.ndarray | None = None
    densities: np.ndarray | None = None


def snapshot_paths(input_dir: Path) -> list[Path]:
    """Snapshots of a run in step order.

    They sit in the run directory itself, or in its data/ subdirectory in older
    runs. Sorted by step number: the names are zero-padded, but a long run
    outgrows the padding.
    """
    paths = list(input_dir.glob("snapshot_*.npz")) or list(
        (input_dir / "data").glob("snapshot_*.npz")
    )
    if not paths:
        raise FileNotFoundError(f"No snapshot_*.npz files found in {input_dir}")
    return sorted(paths, key=snapshot_step)


def snapshot_step(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def snapshot_path(input_dir: Path, step: int) -> Path:
    for path in snapshot_paths(input_dir):
        if snapshot_step(path) == step:
            return path
    raise FileNotFoundError(f"Snapshot step {step} not found in {input_dir}")


def load_frame(path: Path) -> FluidFrame:
    with np.load(path) as data:
        return FluidFrame(
            step=int(data["step"]),
            time=float(data["time"]),
            positions=data["positions"].astype(np.float32),
            velocities=data["velocities"].astype(np.float32),
            densities=data["densities"].astype(np.float32),
        )


def load_frame_positions(path: Path) -> FluidFrame:
    """Positions only, for renderers that take whitewater from elsewhere."""
    with np.load(path) as data:
        return FluidFrame(
            step=int(data["step"]),
            time=float(data["time"]),
            positions=data["positions"].astype(np.float32),
        )
