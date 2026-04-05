from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk

import vtk


def clamp01_from_range(values: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        return (values >= high).astype(np.float32)
    clipped = np.clip(values, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32)


def safe_normalize(vectors: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result = np.zeros_like(vectors, dtype=np.float32)
    np.divide(vectors, np.maximum(norms, eps), out=result, where=norms > eps)
    return result


def linear_weight(distances: np.ndarray, radius: float) -> np.ndarray:
    return np.clip(1.0 - distances / max(radius, 1.0e-8), 0.0, 1.0)


def cubic_kernel(distances: np.ndarray, radius: float) -> np.ndarray:
    q = np.clip(distances / max(radius, 1.0e-8), 0.0, np.inf)
    weights = np.zeros_like(q)
    inner = q < 1.0
    inner_half = q < 0.5
    weights[inner] = (1.0 - q[inner]) ** 3
    weights[inner_half] = 6.0 * (q[inner_half] ** 3 - q[inner_half] ** 2) + 1.0
    return weights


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
class RenderOptions:
    width: int = 1920
    height: int = 1080
    fps: int = 50
    stride: int = 1
    max_frames: int = 0
    field_dims: tuple[int, int, int] = (300, 200, 200)
    fluid_surface_iso_ratio: float = 0.30
    fluid_surface_iso_floor: float = 0.03
    fluid_surface_splat_scale: float = 1.45
    fluid_surface_sigma: float = 1.35
    fluid_surface_smooth_passband: float = 0.10
    render_surface: bool = True
    render_volume: bool = True
    volume_sigma: float = 3.2
    volume_splat_scale: float = 0.6
    diffuse_point_size: float = 1.6
    spray_radius_scale: float = 0.18
    foam_radius_scale: float = 0.28
    bubble_radius_scale: float = 0.16
    surface_opacity: float = 0.2
    water_color: tuple[float, float, float] = (0.40, 0.64, 0.72)
    foam_color: tuple[float, float, float] = (0.95, 0.98, 1.00)
    spray_color: tuple[float, float, float] = (0.90, 0.96, 1.00)
    bubble_color: tuple[float, float, float] = (0.72, 0.84, 0.96)


@dataclass(slots=True)
class DiffuseOptions:
    seed: int = 7
    frame_dt: float = 0.02
    tau_wc_min: float = 2.0
    tau_wc_max: float = 8.0
    tau_ta_min: float = 0.03
    tau_ta_max: float = 0.30
    tau_k_min: float = 0.003
    tau_k_max: float = 0.040
    k_wc: float = 140.0
    k_ta: float = 90.0
    spawn_radius_scale: float = 0.10
    spray_neighbors_max: int = 6
    bubble_neighbors_min: int = 20
    foam_lifetime_min: float = 0.35
    foam_lifetime_max: float = 1.80
    buoyancy: float = 1.3
    drag: float = 0.35
    max_age: float = 2.5
    max_spawn_per_particle: int = 18
    max_particles: int = 900_000
    min_speed: float = 0.08
    jitter_velocity_scale: float = 1.15
    support_scale: float = 1.0
    velocity_radius_scale: float = 1.25


@dataclass(slots=True)
class FluidFrame:
    step: int
    time: float
    positions: np.ndarray
    velocities: np.ndarray
    densities: np.ndarray


@dataclass(slots=True)
class DiffuseState:
    positions: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    velocities: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    kinds: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.uint8))
    lifetime: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
    age: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))


class DiffuseSimulator:
    def __init__(self, config: FluidConfig, options: DiffuseOptions) -> None:
        self.config = config
        self.options = options
        self.rng = np.random.default_rng(options.seed)
        self.state = DiffuseState()

    def step(self, frame: FluidFrame) -> DiffuseState:
        self._advect_existing(frame)
        self._spawn(frame)
        self._classify(frame)
        self._prune()
        return self.state

    def _advect_existing(self, frame: FluidFrame) -> None:
        if self.state.positions.shape[0] == 0:
            return

        dt = self.options.frame_dt
        fluid_vel = interpolate_fluid_velocity(
            frame.positions,
            frame.velocities,
            self.state.positions,
            self.config.support_radius * self.options.velocity_radius_scale,
        )
        gravity = self.config.gravity.astype(np.float32)
        spray_mask = self.state.kinds == 0
        foam_mask = self.state.kinds == 1
        bubble_mask = self.state.kinds == 2

        if np.any(spray_mask):
            self.state.velocities[spray_mask] += gravity * dt
            self.state.positions[spray_mask] += self.state.velocities[spray_mask] * dt

        if np.any(foam_mask):
            self.state.positions[foam_mask] += fluid_vel[foam_mask] * dt
            self.state.lifetime[foam_mask] -= dt

        if np.any(bubble_mask):
            drag_term = (fluid_vel[bubble_mask] - self.state.velocities[bubble_mask]) * self.options.drag
            self.state.velocities[bubble_mask] += (-self.options.buoyancy * gravity + drag_term) * dt
            self.state.positions[bubble_mask] += self.state.velocities[bubble_mask] * dt

        self.state.age += dt

    def _spawn(self, frame: FluidFrame) -> None:
        positions = frame.positions.astype(np.float32, copy=False)
        velocities = frame.velocities.astype(np.float32, copy=False)
        speed = np.linalg.norm(velocities, axis=1)
        active = speed > self.options.min_speed
        if not np.any(active):
            return

        h = self.config.support_radius * self.options.support_scale
        tree = cKDTree(positions)
        neighborhoods = tree.query_ball_point(positions, r=h, workers=-1, return_sorted=False)

        normals = estimate_surface_normals(positions, neighborhoods, h)
        trapped_air = compute_trapped_air_potential(positions, velocities, neighborhoods, h)
        wave_crest = compute_wave_crest_potential(positions, velocities, neighborhoods, normals, h)
        kinetic = clamp01_from_range(0.5 * speed * speed, self.options.tau_k_min, self.options.tau_k_max)

        ita = clamp01_from_range(trapped_air, self.options.tau_ta_min, self.options.tau_ta_max)
        iwc = clamp01_from_range(wave_crest, self.options.tau_wc_min, self.options.tau_wc_max)
        spawn_rate = kinetic * (self.options.k_ta * ita + self.options.k_wc * iwc)
        expected = spawn_rate * self.options.frame_dt

        if not np.any(expected > 0.0):
            return

        integer = np.floor(expected).astype(np.int32)
        fractional = expected - integer
        counts = integer + (self.rng.random(expected.shape[0]) < fractional)
        counts = np.minimum(counts, self.options.max_spawn_per_particle)
        counts[~active] = 0
        total_new = int(counts.sum())
        if total_new == 0:
            return

        spawn_idx = np.repeat(np.nonzero(counts > 0)[0], counts[counts > 0])
        sampled_positions, sampled_velocities = sample_diffuse_particles(
            self.rng,
            positions[spawn_idx],
            velocities[spawn_idx],
            normals[spawn_idx],
            self.config.particle_radius * self.options.spawn_radius_scale,
            self.options.frame_dt,
            self.options.jitter_velocity_scale,
        )

        source_strength = np.maximum(ita[spawn_idx], iwc[spawn_idx])
        sampled_lifetime = (
            self.options.foam_lifetime_min
            + (self.options.foam_lifetime_max - self.options.foam_lifetime_min) * source_strength
        ).astype(np.float32)
        sampled_age = np.zeros(sampled_positions.shape[0], dtype=np.float32)
        sampled_kind = np.ones(sampled_positions.shape[0], dtype=np.uint8)

        self.state.positions = np.concatenate((self.state.positions, sampled_positions.astype(np.float32)), axis=0)
        self.state.velocities = np.concatenate((self.state.velocities, sampled_velocities.astype(np.float32)), axis=0)
        self.state.kinds = np.concatenate((self.state.kinds, sampled_kind), axis=0)
        self.state.lifetime = np.concatenate((self.state.lifetime, sampled_lifetime), axis=0)
        self.state.age = np.concatenate((self.state.age, sampled_age), axis=0)

        if self.state.positions.shape[0] > self.options.max_particles:
            keep = np.argsort(self.state.age)[: self.options.max_particles]
            self._take(keep)

    def _classify(self, frame: FluidFrame) -> None:
        if self.state.positions.shape[0] == 0:
            return
        tree = cKDTree(frame.positions)
        support = tree.query_ball_point(
            self.state.positions,
            r=self.config.support_radius * self.options.support_scale,
            workers=-1,
            return_sorted=False,
        )
        counts = np.fromiter((len(ids) for ids in support), dtype=np.int32, count=len(support))
        kinds = np.full(counts.shape[0], 1, dtype=np.uint8)
        kinds[counts < self.options.spray_neighbors_max] = 0
        kinds[counts > self.options.bubble_neighbors_min] = 2
        self.state.kinds = kinds

    def _prune(self) -> None:
        if self.state.positions.shape[0] == 0:
            return

        domain_min = self.config.domain_min - 0.15
        domain_max = self.config.domain_max + 0.15
        inside = np.all((self.state.positions >= domain_min) & (self.state.positions <= domain_max), axis=1)
        foam_alive = (self.state.kinds != 1) | (self.state.lifetime > 0.0)
        age_alive = self.state.age <= self.options.max_age
        keep = inside & foam_alive & age_alive & np.isfinite(self.state.positions).all(axis=1)
        self._take(np.nonzero(keep)[0])

    def _take(self, keep: np.ndarray) -> None:
        self.state.positions = self.state.positions[keep]
        self.state.velocities = self.state.velocities[keep]
        self.state.kinds = self.state.kinds[keep]
        self.state.lifetime = self.state.lifetime[keep]
        self.state.age = self.state.age[keep]


def estimate_surface_normals(positions: np.ndarray, neighborhoods: list[list[int]], radius: float) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    for i, ids in enumerate(neighborhoods):
        if len(ids) <= 1:
            normals[i] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            continue
        disp = positions[np.asarray(ids, dtype=np.int32)] - positions[i]
        dist = np.linalg.norm(disp, axis=1)
        mask = dist > 1.0e-6
        if not np.any(mask):
            normals[i] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            continue
        disp = disp[mask]
        dist = dist[mask]
        w = linear_weight(dist, radius)[:, None]
        grad = -np.sum(disp / np.maximum(dist[:, None], 1.0e-6) * w, axis=0)
        norm = np.linalg.norm(grad)
        normals[i] = grad / norm if norm > 1.0e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


def compute_trapped_air_potential(
    positions: np.ndarray,
    velocities: np.ndarray,
    neighborhoods: list[list[int]],
    radius: float,
) -> np.ndarray:
    result = np.zeros(positions.shape[0], dtype=np.float32)
    for i, ids in enumerate(neighborhoods):
        if len(ids) <= 1:
            continue
        neighbor_idx = np.asarray(ids, dtype=np.int32)
        disp = positions[i] - positions[neighbor_idx]
        dist = np.linalg.norm(disp, axis=1)
        mask = dist > 1.0e-6
        if not np.any(mask):
            continue
        disp = disp[mask]
        dist = dist[mask]
        vel_diff = velocities[i] - velocities[neighbor_idx][mask]
        vel_mag = np.linalg.norm(vel_diff, axis=1)
        valid = vel_mag > 1.0e-6
        if not np.any(valid):
            continue
        disp = disp[valid]
        dist = dist[valid]
        vel_diff = vel_diff[valid]
        vel_mag = vel_mag[valid]
        xhat = disp / dist[:, None]
        vhat = vel_diff / vel_mag[:, None]
        weights = linear_weight(dist, radius)
        result[i] = np.sum(vel_mag * (1.0 - np.sum(vhat * xhat, axis=1)) * weights, dtype=np.float32)
    return result


def compute_wave_crest_potential(
    positions: np.ndarray,
    velocities: np.ndarray,
    neighborhoods: list[list[int]],
    normals: np.ndarray,
    radius: float,
) -> np.ndarray:
    result = np.zeros(positions.shape[0], dtype=np.float32)
    vhat = safe_normalize(velocities)
    for i, ids in enumerate(neighborhoods):
        if len(ids) <= 1:
            continue
        neighbor_idx = np.asarray(ids, dtype=np.int32)
        disp = positions[i] - positions[neighbor_idx]
        dist = np.linalg.norm(disp, axis=1)
        mask = dist > 1.0e-6
        if not np.any(mask):
            continue
        disp = disp[mask]
        dist = dist[mask]
        nhat = normals[neighbor_idx][mask]
        weights = linear_weight(dist, radius)
        curvature = (1.0 - np.sum(normals[i] * nhat, axis=1)) * weights
        xji = -disp / dist[:, None]
        convex = np.sum(xji * normals[i], axis=1) < 0.0
        if not np.any(convex):
            continue
        delta = 1.0 if float(np.dot(vhat[i], normals[i])) >= 0.6 else 0.0
        result[i] = float(np.sum(curvature[convex], dtype=np.float32) * delta)
    return result


def sample_diffuse_particles(
    rng: np.random.Generator,
    positions: np.ndarray,
    velocities: np.ndarray,
    normals: np.ndarray,
    radius: float,
    dt: float,
    jitter_velocity_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    axis = safe_normalize(velocities)
    fallback = np.abs(axis[:, 1]) > 0.8
    tangent_seed = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (axis.shape[0], 1))
    tangent_seed[fallback] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e1 = safe_normalize(np.cross(axis, tangent_seed))
    zero_e1 = np.linalg.norm(e1, axis=1) < 1.0e-6
    if np.any(zero_e1):
        e1[zero_e1] = safe_normalize(np.cross(normals[zero_e1], tangent_seed[zero_e1]))
    e2 = safe_normalize(np.cross(axis, e1))

    xr = np.sqrt(rng.random(positions.shape[0], dtype=np.float32))
    xt = rng.random(positions.shape[0], dtype=np.float32) * (2.0 * math.pi)
    xh = rng.random(positions.shape[0], dtype=np.float32)

    radial = radius * xr
    axial = np.linalg.norm(velocities, axis=1) * dt * xh
    cos_t = np.cos(xt, dtype=np.float32)
    sin_t = np.sin(xt, dtype=np.float32)

    offset = (
        e1 * (radial * cos_t)[:, None]
        + e2 * (radial * sin_t)[:, None]
        + axis * axial[:, None]
    )
    spawned_positions = positions + offset
    lateral_speed = np.divide(radial, max(dt, 1.0e-4))[:, None] * jitter_velocity_scale
    spawned_velocities = velocities + e1 * (lateral_speed[:, 0] * cos_t)[:, None] + e2 * (
        lateral_speed[:, 0] * sin_t
    )[:, None]
    return spawned_positions.astype(np.float32), spawned_velocities.astype(np.float32)


def interpolate_fluid_velocity(
    fluid_positions: np.ndarray,
    fluid_velocities: np.ndarray,
    query_positions: np.ndarray,
    radius: float,
) -> np.ndarray:
    if query_positions.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    tree = cKDTree(fluid_positions)
    neighborhoods = tree.query_ball_point(query_positions, r=radius, workers=-1, return_sorted=False)
    result = np.zeros((query_positions.shape[0], 3), dtype=np.float32)
    for i, ids in enumerate(neighborhoods):
        if not ids:
            continue
        idx = np.asarray(ids, dtype=np.int32)
        disp = query_positions[i] - fluid_positions[idx]
        dist = np.linalg.norm(disp, axis=1)
        weights = cubic_kernel(dist, radius)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1.0e-6:
            result[i] = fluid_velocities[idx[0]]
            continue
        result[i] = np.sum(fluid_velocities[idx] * weights[:, None], axis=0) / weight_sum
    return result


def vertical_axis_from_gravity(gravity: np.ndarray) -> int:
    if np.any(gravity):
        return int(np.argmax(np.abs(gravity)))
    return 1


def classify_whitewater_fast(frame: FluidFrame, config: FluidConfig) -> tuple[np.ndarray, DiffuseState]:
    positions = frame.positions.astype(np.float32, copy=False)
    velocities = frame.velocities.astype(np.float32, copy=False)
    densities = frame.densities.astype(np.float32, copy=False)
    if positions.shape[0] == 0:
        return positions, DiffuseState()

    h = config.support_radius
    tree = cKDTree(positions)
    counts = tree.query_ball_point(positions, r=1.5 * h, workers=-1, return_length=True).astype(np.float32)

    support_ref = max(float(np.quantile(counts, 0.80)), 1.0)
    support_deficit = np.clip((support_ref - counts) / support_ref, 0.0, 1.0)

    density_ratio = densities / max(config.density0, 1.0e-6)
    density_deficit = np.clip(1.0 - density_ratio, 0.0, 1.0)

    k = min(12, positions.shape[0])
    if k > 1:
        _, nn_idx = tree.query(positions, k=k, workers=-1)
        if nn_idx.ndim == 1:
            nn_idx = nn_idx[:, None]
        neighbor_idx = nn_idx[:, 1:] if nn_idx.shape[1] > 1 else nn_idx
        neighbor_mean_vel = velocities[neighbor_idx].mean(axis=1)
        velocity_mismatch = np.linalg.norm(velocities - neighbor_mean_vel, axis=1)
    else:
        velocity_mismatch = np.linalg.norm(velocities, axis=1)

    speed = np.linalg.norm(velocities, axis=1)
    vaxis = vertical_axis_from_gravity(config.gravity)
    upward_speed = np.maximum(velocities[:, vaxis], 0.0)

    mismatch_ref = max(float(np.quantile(velocity_mismatch, 0.95)), 1.0e-6)
    upward_ref = max(float(np.quantile(upward_speed, 0.95)), 1.0e-6)
    mismatch_score = np.clip(velocity_mismatch / mismatch_ref, 0.0, 1.0)
    upward_score = np.clip(upward_speed / upward_ref, 0.0, 1.0)
    exposure = np.clip(0.62 * support_deficit + 0.38 * density_deficit, 0.0, 1.0)

    heights = positions[:, vaxis]
    surface_level = float(np.quantile(heights, 0.88))
    height_score = np.clip((heights - surface_level + 0.15 * h) / (0.35 * h), 0.0, 1.0)

    spray_mask = (0.45 * exposure + 0.30 * mismatch_score + 0.25 * upward_score > 0.55) & (
        (upward_score > 0.10) | (height_score > 0.25)
    )
    foam_mask = (~spray_mask) & (0.65 * exposure + 0.35 * mismatch_score > 0.42) & (mismatch_score > 0.08)
    bubble_mask = (~spray_mask) & (~foam_mask) & (counts > np.quantile(counts, 0.965)) & (speed < np.quantile(speed, 0.45))

    diffuse_positions = np.concatenate(
        (
            positions[spray_mask],
            positions[foam_mask],
            positions[bubble_mask],
        ),
        axis=0,
    )
    diffuse_velocities = np.concatenate(
        (
            velocities[spray_mask],
            velocities[foam_mask],
            velocities[bubble_mask],
        ),
        axis=0,
    )
    diffuse_kinds = np.concatenate(
        (
            np.zeros(int(spray_mask.sum()), dtype=np.uint8),
            np.ones(int(foam_mask.sum()), dtype=np.uint8),
            np.full(int(bubble_mask.sum()), 2, dtype=np.uint8),
        ),
        axis=0,
    )

    state = DiffuseState(
        positions=diffuse_positions.astype(np.float32, copy=False),
        velocities=diffuse_velocities.astype(np.float32, copy=False),
        kinds=diffuse_kinds,
        lifetime=np.zeros(diffuse_positions.shape[0], dtype=np.float32),
        age=np.zeros(diffuse_positions.shape[0], dtype=np.float32),
    )
    surface_positions = positions[~spray_mask]
    return surface_positions.astype(np.float32, copy=False), state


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
            frames.append(
                FluidFrame(
                    step=int(data["step"]),
                    time=float(data["time"]),
                    positions=data["positions"].astype(np.float32),
                    velocities=data["velocities"].astype(np.float32),
                    densities=data["densities"].astype(np.float32),
                )
            )
    return frames


def load_frame_by_step(input_dir: Path, step: int) -> FluidFrame:
    path = input_dir / f"snapshot_{step:05d}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Snapshot not found: {path}")
    with np.load(path) as data:
        return FluidFrame(
            step=int(data["step"]),
            time=float(data["time"]),
            positions=data["positions"].astype(np.float32),
            velocities=data["velocities"].astype(np.float32),
            densities=data["densities"].astype(np.float32),
        )


def load_frames_until_step(input_dir: Path, step: int) -> list[FluidFrame]:
    snapshot_paths = sorted(path for path in input_dir.glob("snapshot_*.npz") if int(path.stem.split("_")[1]) <= step)
    if not snapshot_paths:
        raise FileNotFoundError(f"No snapshots found up to step {step} in {input_dir}")
    frames: list[FluidFrame] = []
    for path in snapshot_paths:
        with np.load(path) as data:
            frames.append(
                FluidFrame(
                    step=int(data["step"]),
                    time=float(data["time"]),
                    positions=data["positions"].astype(np.float32),
                    velocities=data["velocities"].astype(np.float32),
                    densities=data["densities"].astype(np.float32),
                )
            )
    if frames[-1].step != step:
        raise FileNotFoundError(f"Snapshot step {step} not found in {input_dir}")
    return frames


def ndarray_to_vtk_points(points: np.ndarray) -> vtk.vtkPoints:
    vtk_points = vtk.vtkPoints()
    vtk_array = numpy_to_vtk(points.astype(np.float32), deep=True)
    vtk_array.SetNumberOfComponents(3)
    vtk_points.SetData(vtk_array)
    return vtk_points


def make_polydata(points: np.ndarray) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()
    poly.SetPoints(ndarray_to_vtk_points(points))
    verts = vtk.vtkCellArray()
    count = points.shape[0]
    verts.AllocateEstimate(count, 1)
    for i in range(count):
        verts.InsertNextCell(1)
        verts.InsertCellPoint(i)
    poly.SetVerts(verts)
    return poly


def make_vtk_image_data(rgb: np.ndarray) -> vtk.vtkImageData:
    image = np.ascontiguousarray(np.clip(rgb, 0.0, 1.0) * 255.0, dtype=np.uint8)
    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(image.shape[1], image.shape[0], 1)
    vtk_image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 3)
    scalars = numpy_to_vtk(image.reshape(-1, 3), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    scalars.SetNumberOfComponents(3)
    vtk_image.GetPointData().SetScalars(scalars)
    return vtk_image


class VTKRenderer:
    def __init__(self, config: FluidConfig, camera: CameraState, render_options: RenderOptions) -> None:
        self.config = config
        self.render_options = render_options
        self.surface_input = vtk.vtkProgrammableSource()
        self.surface_input.SetExecuteMethod(self._update_surface_source)
        self.surface_points = np.empty((0, 3), dtype=np.float32)

        dims = render_options.field_dims
        self.surface_splatter = vtk.vtkGaussianSplatter()
        self.surface_splatter.SetInputConnection(self.surface_input.GetOutputPort())
        self.surface_splatter.SetRadius(config.particle_diameter * render_options.fluid_surface_splat_scale)
        self.surface_splatter.SetExponentFactor(-10.0)
        self.surface_splatter.ScalarWarpingOff()
        self.surface_splatter.SetSampleDimensions(*dims)
        self.surface_splatter.SetModelBounds(
            config.domain_min[0],
            config.domain_max[0],
            config.domain_min[1],
            config.domain_max[1],
            config.domain_min[2],
            config.domain_max[2],
        )

        self.volume_splatter = vtk.vtkGaussianSplatter()
        self.volume_splatter.SetInputConnection(self.surface_input.GetOutputPort())
        self.volume_splatter.SetRadius(config.particle_diameter * render_options.volume_splat_scale)
        self.volume_splatter.SetExponentFactor(-10.0)
        self.volume_splatter.ScalarWarpingOff()
        self.volume_splatter.SetSampleDimensions(*dims)
        self.volume_splatter.SetModelBounds(
            config.domain_min[0],
            config.domain_max[0],
            config.domain_min[1],
            config.domain_max[1],
            config.domain_min[2],
            config.domain_max[2],
        )

        self.surface_blur = vtk.vtkImageGaussianSmooth()
        self.surface_blur.SetInputConnection(self.surface_splatter.GetOutputPort())
        self.surface_blur.SetStandardDeviations(
            render_options.fluid_surface_sigma,
            render_options.fluid_surface_sigma,
            render_options.fluid_surface_sigma,
        )
        self.surface_blur.SetRadiusFactors(2.5, 2.5, 2.5)

        self.surface_field = vtk.vtkImageAnisotropicDiffusion3D()
        self.surface_field.SetInputConnection(self.surface_blur.GetOutputPort())
        self.surface_field.SetNumberOfIterations(6)
        self.surface_field.SetDiffusionThreshold(5.0)
        self.surface_field.FacesOn()
        self.surface_field.CornersOff()

        self.volume_field = vtk.vtkImageGaussianSmooth()
        self.volume_field.SetInputConnection(self.volume_splatter.GetOutputPort())
        self.volume_field.SetStandardDeviations(
            render_options.volume_sigma,
            render_options.volume_sigma,
            render_options.volume_sigma,
        )
        self.volume_field.SetRadiusFactors(3.0, 3.0, 3.0)

        self.surface_contour = vtk.vtkFlyingEdges3D()
        self.surface_contour.SetInputConnection(self.surface_field.GetOutputPort())
        self.surface_contour.SetValue(0, render_options.fluid_surface_iso_floor)

        self.surface_connectivity = vtk.vtkConnectivityFilter()
        self.surface_connectivity.SetInputConnection(self.surface_contour.GetOutputPort())
        self.surface_connectivity.SetExtractionModeToLargestRegion()

        self.surface_triangles = vtk.vtkTriangleFilter()
        self.surface_triangles.SetInputConnection(self.surface_connectivity.GetOutputPort())

        self.surface_normals = vtk.vtkPolyDataNormals()
        self.surface_smooth = vtk.vtkWindowedSincPolyDataFilter()
        self.surface_smooth.SetInputConnection(self.surface_triangles.GetOutputPort())
        self.surface_smooth.SetNumberOfIterations(56)
        self.surface_smooth.BoundarySmoothingOn()
        self.surface_smooth.FeatureEdgeSmoothingOff()
        self.surface_smooth.SetFeatureAngle(80.0)
        self.surface_smooth.SetPassBand(render_options.fluid_surface_smooth_passband)
        self.surface_smooth.NonManifoldSmoothingOn()
        self.surface_smooth.NormalizeCoordinatesOn()

        self.field_spacing = tuple(
            float((config.domain_max[i] - config.domain_min[i]) / max(dims[i] - 1, 1)) for i in range(3)
        )
        self.field_extent = (0, dims[0] - 1, 0, dims[1] - 1, 0, dims[2] - 1)
        self.volume_stencil_source = vtk.vtkPolyDataToImageStencil()
        self.volume_stencil_source.SetInputConnection(self.surface_smooth.GetOutputPort())
        self.volume_stencil_source.SetOutputOrigin(*[float(v) for v in config.domain_min])
        self.volume_stencil_source.SetOutputSpacing(*self.field_spacing)
        self.volume_stencil_source.SetOutputWholeExtent(*self.field_extent)

        self.volume_mask = vtk.vtkImageStencil()
        self.volume_mask.SetInputConnection(self.volume_field.GetOutputPort())
        self.volume_mask.SetStencilConnection(self.volume_stencil_source.GetOutputPort())
        self.volume_mask.ReverseStencilOff()
        self.volume_mask.SetBackgroundValue(0.0)

        self.volume_body_blur = vtk.vtkImageGaussianSmooth()
        self.volume_body_blur.SetInputConnection(self.volume_mask.GetOutputPort())
        self.volume_body_blur.SetStandardDeviations(1.2, 1.2, 1.2)
        self.volume_body_blur.SetRadiusFactors(2.0, 2.0, 2.0)

        self.volume_body = vtk.vtkImageStencil()
        self.volume_body.SetInputConnection(self.volume_body_blur.GetOutputPort())
        self.volume_body.SetStencilConnection(self.volume_stencil_source.GetOutputPort())
        self.volume_body.ReverseStencilOff()
        self.volume_body.SetBackgroundValue(0.0)

        self.surface_normals = vtk.vtkPolyDataNormals()
        self.surface_normals.SetInputConnection(self.surface_smooth.GetOutputPort())
        self.surface_normals.SetFeatureAngle(80.0)
        self.surface_normals.ConsistencyOn()
        self.surface_normals.SplittingOff()
        self.surface_normals.AutoOrientNormalsOn()

        self.surface_mapper = vtk.vtkPolyDataMapper()
        self.surface_mapper.SetInputConnection(self.surface_normals.GetOutputPort())
        self.surface_mapper.ScalarVisibilityOff()

        self.surface_actor = vtk.vtkActor()
        self.surface_actor.SetMapper(self.surface_mapper)
        self.surface_actor.GetProperty().SetInterpolationToPBR()
        self.surface_actor.GetProperty().SetColor(*render_options.water_color)
        self.surface_actor.GetProperty().SetOpacity(render_options.surface_opacity)
        self.surface_actor.GetProperty().SetMetallic(0.0)
        self.surface_actor.GetProperty().SetRoughness(0.05)
        self.surface_actor.GetProperty().SetBaseIOR(1.333)
        self.surface_actor.GetProperty().SetCoatStrength(0.65)
        self.surface_actor.GetProperty().SetCoatRoughness(0.03)
        self.surface_actor.GetProperty().SetCoatIOR(1.333)
        self.surface_actor.GetProperty().SetAmbient(0.04)
        self.surface_actor.GetProperty().SetDiffuse(0.82)
        self.surface_actor.GetProperty().SetSpecular(0.55)
        self.surface_actor.GetProperty().SetSpecularPower(96.0)
        self.surface_actor.GetProperty().SetSpecularColor(0.97, 0.99, 1.0)

        self.volume_actor: vtk.vtkVolume | None = None
        if render_options.render_volume:
            self.volume_mapper = vtk.vtkSmartVolumeMapper()
            self.volume_mapper.SetInputConnection(self.volume_body.GetOutputPort())
            self.volume_mapper.SetBlendModeToComposite()
            self.volume_mapper.SetAutoAdjustSampleDistances(0)

            self.volume_color = vtk.vtkColorTransferFunction()
            self.volume_opacity = vtk.vtkPiecewiseFunction()
            self.volume_gradient_opacity = vtk.vtkPiecewiseFunction()
            self.volume_property = vtk.vtkVolumeProperty()
            self.volume_property.SetColor(self.volume_color)
            self.volume_property.SetScalarOpacity(self.volume_opacity)
            self.volume_property.SetGradientOpacity(self.volume_gradient_opacity)
            self.volume_property.SetInterpolationTypeToLinear()
            self.volume_property.ShadeOff()
            self.volume_property.SetAmbient(1.0)
            self.volume_property.SetDiffuse(0.0)
            self.volume_property.SetSpecular(0.0)
            self.volume_property.SetSpecularPower(1.0)
            self.volume_property.SetScalarOpacityUnitDistance(max(config.particle_diameter * 0.5, 1.0e-4))

            self.volume_actor = vtk.vtkVolume()
            self.volume_actor.SetMapper(self.volume_mapper)
            self.volume_actor.SetProperty(self.volume_property)

        self.spray_actor = self._make_diffuse_actor(render_options.spray_color, 0.06)
        self.foam_actor = self._make_diffuse_actor(render_options.foam_color, 0.10)
        self.bubble_actor = self._make_diffuse_actor(render_options.bubble_color, 0.04)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.62, 0.63, 0.60)
        self.renderer.SetBackground2(0.82, 0.82, 0.79)
        self.renderer.SetGradientBackground(True)
        self.renderer.UseImageBasedLightingOn()
        self.renderer.UseDepthPeelingOn()
        self.renderer.SetMaximumNumberOfPeels(32)
        self.renderer.SetOcclusionRatio(0.08)
        self.renderer.AutomaticLightCreationOff()
        self.environment_texture = self._make_environment_cubemap()
        self.renderer.SetEnvironmentTexture(self.environment_texture, False)
        if render_options.render_surface:
            self.renderer.AddActor(self.surface_actor)
        if self.volume_actor is not None:
            self.renderer.AddVolume(self.volume_actor)
        self.renderer.AddActor(self.spray_actor)
        self.renderer.AddActor(self.foam_actor)
        self.renderer.AddActor(self.bubble_actor)
        self._add_domain_outline()
        self._add_lights()

        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.AddRenderer(self.renderer)
        self.window.SetSize(render_options.width, render_options.height)
        self.window.SetMultiSamples(0)
        self.window.SetAlphaBitPlanes(1)

        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(*camera.position)
        cam.SetFocalPoint(*camera.focal_point)
        cam.SetViewUp(*camera.view_up)
        cam.SetClippingRange(*camera.clipping_range)
        cam.SetViewAngle(26.0)

        self.image_filter = vtk.vtkWindowToImageFilter()
        self.image_filter.SetInput(self.window)
        self.image_filter.SetInputBufferTypeToRGB()
        self.image_filter.ReadFrontBufferOff()

        self.writer = vtk.vtkPNGWriter()

    def _update_surface_source(self) -> None:
        output = self.surface_input.GetPolyDataOutput()
        output.ShallowCopy(make_polydata(self.surface_points))

    def _make_diffuse_actor(self, color: tuple[float, float, float], opacity: float) -> vtk.vtkActor:
        poly = vtk.vtkPolyData()
        poly.SetPoints(ndarray_to_vtk_points(np.empty((0, 3), dtype=np.float32)))
        mapper = vtk.vtkPointGaussianMapper()
        mapper.SetInputData(poly)
        mapper.SetScaleFactor(self.config.particle_radius * self.render_options.diffuse_point_size)
        mapper.EmissiveOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(opacity)
        actor.GetProperty().SetInterpolationToPhong()
        actor._poly = poly  # type: ignore[attr-defined]
        actor._mapper = mapper  # type: ignore[attr-defined]
        return actor

    def _add_domain_outline(self) -> None:
        box = vtk.vtkOutlineSource()
        box.SetBounds(
            self.config.domain_min[0],
            self.config.domain_max[0],
            self.config.domain_min[1],
            self.config.domain_max[1],
            self.config.domain_min[2],
            self.config.domain_max[2],
        )
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(box.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.40, 0.47, 0.55)
        actor.GetProperty().SetOpacity(0.25)
        self.renderer.AddActor(actor)

    def _make_environment_cubemap(self) -> vtk.vtkTexture:
        size = 64
        y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

        def face(top: tuple[float, float, float], bottom: tuple[float, float, float]) -> vtk.vtkImageData:
            top_rgb = np.asarray(top, dtype=np.float32)
            bottom_rgb = np.asarray(bottom, dtype=np.float32)
            grad = bottom_rgb[None, None, :] * (1.0 - y[..., None]) + top_rgb[None, None, :] * y[..., None]
            v = 0.12 * np.exp(-((x - 0.5) ** 2) / 0.035)
            light = np.repeat(v[:, :, None], 3, axis=2)
            rgb = np.clip(grad + light, 0.0, 1.0)
            return make_vtk_image_data(rgb)

        faces = [
            face((0.98, 0.98, 0.97), (0.72, 0.73, 0.72)),
            face((0.72, 0.73, 0.72), (0.98, 0.98, 0.97)),
            face((0.95, 0.94, 0.92), (0.72, 0.73, 0.72)),
            face((0.95, 0.94, 0.92), (0.72, 0.73, 0.72)),
            face((0.94, 0.95, 0.96), (0.70, 0.72, 0.74)),
            face((0.94, 0.95, 0.96), (0.70, 0.72, 0.74)),
        ]

        texture = vtk.vtkTexture()
        texture.CubeMapOn()
        texture.InterpolateOn()
        texture.MipmapOn()
        for idx, image in enumerate(faces):
            texture.SetInputDataObject(idx, image)
        return texture

    def _add_lights(self) -> None:
        self.renderer.SetAmbient(0.28, 0.29, 0.30)

        top = vtk.vtkLight()
        top.SetLightTypeToSceneLight()
        top.SetPosition(0.72, 2.8, 0.36)
        top.SetFocalPoint(0.72, 0.30, 0.36)
        top.SetColor(1.0, 0.99, 0.97)
        top.SetIntensity(1.10)
        self.renderer.AddLight(top)

        key = vtk.vtkLight()
        key.SetLightTypeToSceneLight()
        key.SetPosition(2.6, 2.4, 1.8)
        key.SetFocalPoint(0.72, 0.30, 0.36)
        key.SetColor(1.0, 0.98, 0.95)
        key.SetIntensity(1.20)
        self.renderer.AddLight(key)

        fill = vtk.vtkLight()
        fill.SetLightTypeToSceneLight()
        fill.SetPosition(-2.1, 1.6, 2.4)
        fill.SetFocalPoint(0.72, 0.30, 0.36)
        fill.SetColor(0.94, 0.98, 1.0)
        fill.SetIntensity(0.30)
        self.renderer.AddLight(fill)

        rim = vtk.vtkLight()
        rim.SetLightTypeToSceneLight()
        rim.SetPosition(0.4, 2.2, -2.2)
        rim.SetFocalPoint(0.72, 0.30, 0.36)
        rim.SetColor(0.84, 0.95, 1.0)
        rim.SetIntensity(0.1)
        self.renderer.AddLight(rim)

        bounce = vtk.vtkLight()
        bounce.SetLightTypeToSceneLight()
        bounce.SetPosition(0.72, -1.4, 0.36)
        bounce.SetFocalPoint(0.72, 0.30, 0.36)
        bounce.SetColor(0.96, 0.98, 1.0)
        bounce.SetIntensity(0.35)
        self.renderer.AddLight(bounce)

    def update(self, fluid_positions: np.ndarray, diffuse: DiffuseState) -> None:
        self.surface_points = fluid_positions.astype(np.float32, copy=False)
        self.surface_input.Modified()
        self._update_surface_isovalue()
        self._update_volume_transfer()
        self._set_diffuse_points(self.spray_actor, diffuse.positions[diffuse.kinds == 0], self.render_options.spray_radius_scale)
        self._set_diffuse_points(self.foam_actor, diffuse.positions[diffuse.kinds == 1], self.render_options.foam_radius_scale)
        self._set_diffuse_points(self.bubble_actor, diffuse.positions[diffuse.kinds == 2], self.render_options.bubble_radius_scale)

    def _update_surface_isovalue(self) -> None:
        self.surface_field.Update()
        scalars = self.surface_field.GetOutput().GetPointData().GetScalars()
        if scalars is None:
            return
        peak = max(float(scalars.GetRange()[1]), 1.0e-6)
        self.surface_contour.SetValue(
            0,
            max(self.render_options.fluid_surface_iso_floor, self.render_options.fluid_surface_iso_ratio * peak),
        )

    def _update_volume_transfer(self) -> None:
        if self.volume_actor is None:
            return
        self.volume_body.Update()
        spacing = self.volume_body.GetOutput().GetSpacing()
        step = max(min(spacing), 1.0e-4)
        self.volume_mapper.SetSampleDistance(step)
        self.volume_property.SetScalarOpacityUnitDistance(step * 2.2)
        scalars = self.volume_body.GetOutput().GetPointData().GetScalars()
        if scalars is None:
            return
        value_range = scalars.GetRange()
        peak = max(float(value_range[1]), 1.0e-6)
        core_low = 0.30 * peak
        core_mid = 0.56 * peak
        core_high = 0.82 * peak
        self.volume_color.RemoveAllPoints()
        self.volume_color.AddRGBPoint(0.00 * peak, 0.82, 0.88, 0.90)
        self.volume_color.AddRGBPoint(core_low, 0.58, 0.72, 0.78)
        self.volume_color.AddRGBPoint(core_mid, 0.36, 0.52, 0.62)
        self.volume_color.AddRGBPoint(core_high, 0.22, 0.34, 0.46)
        self.volume_color.AddRGBPoint(1.00 * peak, 0.14, 0.22, 0.32)
        self.volume_opacity.RemoveAllPoints()
        self.volume_opacity.AddPoint(0.00 * peak, 0.00)
        self.volume_opacity.AddPoint(0.16 * peak, 0.000)
        self.volume_opacity.AddPoint(core_low, 0.0010)
        self.volume_opacity.AddPoint(core_mid, 0.005)
        self.volume_opacity.AddPoint(core_high, 0.014)
        self.volume_opacity.AddPoint(1.00 * peak, 0.026)
        self.volume_gradient_opacity.RemoveAllPoints()
        self.volume_gradient_opacity.AddPoint(0.0, 1.0)
        self.volume_gradient_opacity.AddPoint(10.0 / step, 1.0)

    def _set_diffuse_points(self, actor: vtk.vtkActor, points: np.ndarray, scale: float) -> None:
        poly = actor._poly  # type: ignore[attr-defined]
        mapper = actor._mapper  # type: ignore[attr-defined]
        if points.shape[0] == 0:
            poly.SetPoints(ndarray_to_vtk_points(np.empty((0, 3), dtype=np.float32)))
        else:
            poly.SetPoints(ndarray_to_vtk_points(points.astype(np.float32, copy=False)))
        poly.Modified()
        mapper.SetScaleFactor(self.config.particle_radius * self.render_options.diffuse_point_size * scale)

    def render_png(self, output_path: Path) -> None:
        self.window.Render()
        self.image_filter.Modified()
        self.image_filter.Update()
        self.writer.SetFileName(str(output_path))
        self.writer.SetInputConnection(self.image_filter.GetOutputPort())
        self.writer.Write()


def compute_sample_dimensions(bounds_min: np.ndarray, bounds_max: np.ndarray, spacing: float) -> tuple[int, int, int]:
    span = np.maximum(bounds_max - bounds_min, spacing)
    dims = np.ceil(span / max(spacing, 1.0e-4)).astype(int) + 1
    dims = np.clip(dims, 48, 256)
    return int(dims[0]), int(dims[1]), int(dims[2])


def encode_mp4(frame_dir: Path, output_path: Path, fps: int) -> None:
    ffmpeg = "ffmpeg"
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VTK renderer with diffuse spray/foam/bubble post-processing.")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/dambreak_dt0002_64000p_2500steps_nu1em3"))
    parser.add_argument("--camera-json", type=Path, default=Path("outputs/render_test_camera.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--step", type=int, default=None, help="Render a single snapshot step, e.g. 500")
    parser.add_argument("--diffuse-mode", choices=("fast", "temporal", "none"), default="fast")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    config = FluidConfig.from_json(input_dir / "config.json")
    camera = CameraState.from_json(args.camera_json)
    render_options = RenderOptions(
        width=args.width,
        height=args.height,
        fps=args.fps,
        stride=args.stride,
        max_frames=args.max_frames,
    )
    diffuse_options = DiffuseOptions(frame_dt=1.0 / args.fps)

    output_dir = args.output_dir or (input_dir / "vtk_diffuse_render")
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    write_only_last = args.step is not None
    if args.step is not None:
        if args.diffuse_mode == "temporal":
            frames = load_frames_until_step(input_dir, args.step)
        else:
            frames = [load_frame_by_step(input_dir, args.step)]
    else:
        frames = load_frames(input_dir, args.stride, args.max_frames)
    simulator = DiffuseSimulator(config, diffuse_options) if args.diffuse_mode == "temporal" else None
    renderer = VTKRenderer(config, camera, render_options)

    for frame_idx, frame in enumerate(frames):
        if args.diffuse_mode == "temporal":
            assert simulator is not None
            surface_positions, diffuse = frame.positions, simulator.step(frame)
        elif args.diffuse_mode == "fast":
            surface_positions, diffuse = classify_whitewater_fast(frame, config)
        else:
            surface_positions, diffuse = frame.positions, DiffuseState()
        renderer.update(surface_positions, diffuse)
        should_write = (not write_only_last) or (frame_idx == len(frames) - 1)
        if should_write:
            output_name = f"frame_{frame.step:05d}.png" if write_only_last else f"frame_{frame_idx:05d}.png"
            renderer.render_png(frame_dir / output_name)
        print(
            f"frame={frame_idx + 1}/{len(frames)} step={frame.step} "
            f"surface={surface_positions.shape[0]} diffuse={diffuse.positions.shape[0]} mode={args.diffuse_mode}"
        )

    if (not args.no_video) and (not write_only_last):
        encode_mp4(frame_dir, output_dir / f"{input_dir.name}_vtk_diffuse.mp4", args.fps)


if __name__ == "__main__":
    main()
