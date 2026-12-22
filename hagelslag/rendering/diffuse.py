from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .dataset import FluidConfig, FluidFrame


def safe_normalize(vectors: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result = np.zeros_like(vectors, dtype=np.float32)
    np.divide(vectors, np.maximum(norms, eps), out=result, where=norms > eps)
    return result


def cubic_kernel(distances: np.ndarray, radius: float) -> np.ndarray:
    q = np.clip(distances / max(radius, 1.0e-8), 0.0, np.inf)
    weights = np.zeros_like(q)
    inner = q < 1.0
    inner_half = q < 0.5
    weights[inner] = (1.0 - q[inner]) ** 3
    weights[inner_half] = 6.0 * (q[inner_half] ** 3 - q[inner_half] ** 2) + 1.0
    return weights


@dataclass(slots=True)
class DiffuseOptions:
    seed: int = 7
    frame_dt: float = 0.02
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
    jitter_velocity_scale: float = 1.15
    velocity_radius_scale: float = 1.25
    whitewater_neighbors: int = 32
    whitewater_chunk_size: int = 32768
    surface_neighbors_max: int = 20
    whitewater_seed_rate: float = 300.0


@dataclass(slots=True)
class DiffuseState:
    positions: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    velocities: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    kinds: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.uint8))
    lifetime: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
    age: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))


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
    use_x_axis_seed = np.abs(axis[:, 1]) > 0.8
    tangent_seed = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (axis.shape[0], 1))
    tangent_seed[use_x_axis_seed] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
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
    offset = e1 * (radial * cos_t)[:, None] + e2 * (radial * sin_t)[:, None] + axis * axial[:, None]
    spawned_positions = positions + offset
    lateral_speed = np.divide(radial, max(dt, 1.0e-4))[:, None] * jitter_velocity_scale
    spawned_velocities = velocities + e1 * (lateral_speed[:, 0] * cos_t)[:, None] + e2 * (lateral_speed[:, 0] * sin_t)[:, None]
    return spawned_positions.astype(np.float32), spawned_velocities.astype(np.float32)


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
    tree = cKDTree(positions)
    k = min(12, positions.shape[0])
    h = config.support_radius
    if k > 1:
        distances, nn_idx = tree.query(positions, k=k, workers=-1)
        if nn_idx.ndim == 1:
            distances = distances[:, None]
            nn_idx = nn_idx[:, None]
        neighbor_idx = nn_idx[:, 1:]
        neighbor_mean_vel = velocities[neighbor_idx].mean(axis=1)
        velocity_mismatch = np.linalg.norm(velocities - neighbor_mean_vel, axis=1)
        local_span = distances[:, -1]
        dense_span = float(np.quantile(local_span, 0.80))
        exposed_span = max(float(np.quantile(local_span, 0.99)), dense_span + 1.0e-6)
        support_deficit = np.clip((local_span - dense_span) / (exposed_span - dense_span), 0.0, 1.0)
    else:
        velocity_mismatch = np.linalg.norm(velocities, axis=1)
        support_deficit = np.ones(positions.shape[0], dtype=np.float32)
    density_ratio = densities / max(config.density0, 1.0e-6)
    density_deficit = np.clip(1.0 - density_ratio, 0.0, 1.0)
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
    spray_mask = (0.45 * exposure + 0.30 * mismatch_score + 0.25 * upward_score > 0.55) & ((upward_score > 0.10) | (height_score > 0.25))
    foam_mask = (
        (~spray_mask)
        & (exposure > 0.18)
        & (0.65 * exposure + 0.35 * mismatch_score > 0.42)
        & (mismatch_score > 0.08)
    )
    bubble_mask = (
        (~spray_mask)
        & (~foam_mask)
        & (exposure > 0.22)
        & (density_deficit > 0.02)
        & (mismatch_score > 0.12)
        & (speed < np.quantile(speed, 0.60))
    )
    diffuse_positions = np.concatenate((positions[spray_mask], positions[foam_mask], positions[bubble_mask]), axis=0)
    diffuse_velocities = np.concatenate((velocities[spray_mask], velocities[foam_mask], velocities[bubble_mask]), axis=0)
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
    return positions, state


@dataclass(slots=True)
class WhitewaterPotentials:
    trapped_air: np.ndarray
    wave_crest: np.ndarray
    vorticity: np.ndarray
    kinetic_energy: np.ndarray
    neighbor_count: np.ndarray
    normals: np.ndarray


class SPlisWhitewaterSimulator:
    """Vectorized post-process whitewater generator.

    This follows the SPlisHSPlasH FoamGenerator structure: first analyse the
    complete input sequence to calibrate trapped-air and wave-crest potentials,
    then advect and emit spray, foam, and bubbles frame by frame.  Neighbours
    are queried in bounded chunks, avoiding Python neighbour-list loops and the
    multi-gigabyte temporary lists they create for large particle sets.
    """

    def __init__(self, config: FluidConfig, options: DiffuseOptions) -> None:
        self.config = config
        self.options = options
        self.rng = np.random.default_rng(options.seed)
        self.state = DiffuseState()
        self._potentials: dict[int, WhitewaterPotentials] = {}
        self._limits: tuple[float, float, float, float] | None = None

    def prepare(self, frames: list[FluidFrame]) -> None:
        if not frames:
            raise ValueError("Whitewater preparation requires at least one frame.")
        maxima: list[tuple[float, float, float]] = []
        for frame in frames:
            potentials = self._compute_potentials(frame)
            self._potentials[frame.step] = potentials
            maxima.append(
                (
                    float(np.max(potentials.trapped_air, initial=0.0)),
                    float(np.max(potentials.wave_crest, initial=0.0)),
                    float(np.max(potentials.vorticity, initial=0.0)),
                    float(np.max(potentials.kinetic_energy, initial=0.0)),
                )
            )
        values = np.asarray(maxima, dtype=np.float32)
        self._limits = tuple(float(max(value, 1.0e-6)) for value in values.mean(axis=0))

    def step(self, frame: FluidFrame) -> DiffuseState:
        potentials = self._potentials.get(frame.step)
        if potentials is None:
            potentials = self._compute_potentials(frame)
        if self._limits is None:
            self._limits = (
                max(float(np.max(potentials.trapped_air, initial=0.0)), 1.0e-6),
                max(float(np.max(potentials.wave_crest, initial=0.0)), 1.0e-6),
                max(float(np.max(potentials.vorticity, initial=0.0)), 1.0e-6),
                max(float(np.max(potentials.kinetic_energy, initial=0.0)), 1.0e-6),
            )
        tree = cKDTree(frame.positions)
        self._advect_existing(frame, tree)
        self._spawn(frame, potentials)
        self._classify(tree, frame.positions)
        self._prune()
        return self.state

    def _compute_potentials(self, frame: FluidFrame) -> WhitewaterPotentials:
        positions = np.ascontiguousarray(frame.positions, dtype=np.float32)
        velocities = np.ascontiguousarray(frame.velocities, dtype=np.float32)
        n = positions.shape[0]
        if n == 0:
            empty = np.empty((0,), dtype=np.float32)
            return WhitewaterPotentials(
                empty,
                empty,
                empty,
                empty,
                np.empty((0,), dtype=np.int16),
                np.empty((0, 3), dtype=np.float32),
            )
        tree = cKDTree(positions)
        h = float(self.config.support_radius)
        neighbor_count = np.zeros(n, dtype=np.int16)
        normals = np.zeros((n, 3), dtype=np.float32)
        for start, stop, distances, indices in self._neighbor_chunks(tree, positions, h):
            valid = (indices < n) & (distances > 1.0e-7)
            counts = valid.sum(axis=1)
            neighbor_count[start:stop] = counts
            surface = (counts >= 5) & (counts <= self.options.surface_neighbors_max)
            if not np.any(surface):
                continue
            safe_indices = np.minimum(indices, n - 1)
            disp = positions[start:stop, None, :] - positions[safe_indices]
            inv_dist = np.divide(1.0, distances, out=np.zeros_like(distances), where=valid)
            q = np.clip(distances / h, 0.0, 1.0)
            grad_weight = (1.0 - q) ** 2 * inv_dist * valid
            normal = np.sum(disp * grad_weight[..., None], axis=1)
            normal = safe_normalize(normal.astype(np.float32))
            chunk_normals = normals[start:stop]
            chunk_normals[surface] = normal[surface]

        trapped_air = np.zeros(n, dtype=np.float32)
        wave_crest = np.zeros(n, dtype=np.float32)
        vorticity = np.zeros(n, dtype=np.float32)
        for start, stop, distances, indices in self._neighbor_chunks(tree, positions, h):
            valid = (indices < n) & (distances > 1.0e-7)
            safe_indices = np.minimum(indices, n - 1)
            disp = positions[start:stop, None, :] - positions[safe_indices]
            inv_dist = np.divide(1.0, distances, out=np.zeros_like(distances), where=valid)
            direction = disp * inv_dist[..., None]
            dv = velocities[start:stop, None, :] - velocities[safe_indices]
            dv_norm = np.linalg.norm(dv, axis=2)
            dv_hat = np.divide(dv, np.maximum(dv_norm[..., None], 1.0e-7), out=np.zeros_like(dv), where=dv_norm[..., None] > 1.0e-7)
            q = np.clip(distances / h, 0.0, 1.0)
            weight = (1.0 - q) ** 3 * valid
            trapped_air[start:stop] = np.sum(
                dv_norm * (1.0 - np.sum(dv_hat * direction, axis=2)) * weight,
                axis=1,
                dtype=np.float32,
            )
            normal_i = normals[start:stop]
            normal_j = normals[safe_indices]
            normal_strength = np.linalg.norm(normal_i, axis=1)
            v_hat = safe_normalize(velocities[start:stop])
            crest_active = (normal_strength > 1.0e-6) & (np.sum(v_hat * normal_i, axis=1) >= 0.6)
            convex = np.sum(direction * normal_i[:, None, :], axis=2) > 0.0
            curvature = (1.0 - np.sum(normal_i[:, None, :] * normal_j, axis=2)) * weight * convex
            wave_crest[start:stop] = np.where(crest_active, np.sum(curvature, axis=1, dtype=np.float32), 0.0)
            angular = np.cross(disp, dv) * np.divide(
                1.0,
                np.maximum(distances[..., None] ** 2, 1.0e-8),
            )
            angular *= weight[..., None]
            weight_sum = np.sum(weight, axis=1)
            vorticity[start:stop] = np.divide(
                np.linalg.norm(np.sum(angular, axis=1), axis=1),
                np.maximum(weight_sum, 1.0e-6),
            ).astype(np.float32)

        kinetic = (0.5 * np.einsum("ij,ij->i", velocities, velocities)).astype(np.float32)
        return WhitewaterPotentials(trapped_air, wave_crest, vorticity, kinetic, neighbor_count, normals)

    def _neighbor_chunks(self, tree: cKDTree, positions: np.ndarray, radius: float):
        n = positions.shape[0]
        k = min(max(self.options.whitewater_neighbors, 2), n)
        for start in range(0, n, self.options.whitewater_chunk_size):
            stop = min(start + self.options.whitewater_chunk_size, n)
            distances, indices = tree.query(
                positions[start:stop],
                k=k,
                distance_upper_bound=radius,
                workers=-1,
            )
            if k == 1:
                distances = distances[:, None]
                indices = indices[:, None]
            yield start, stop, distances.astype(np.float32, copy=False), indices.astype(np.int64, copy=False)

    def _advect_existing(self, frame: FluidFrame, tree: cKDTree) -> None:
        if self.state.positions.shape[0] == 0:
            return
        dt = self.options.frame_dt
        fluid_vel = self._interpolate_velocity(tree, frame.positions, frame.velocities, self.state.positions)
        gravity = self.config.gravity.astype(np.float32)
        spray = self.state.kinds == 0
        foam = self.state.kinds == 1
        bubbles = self.state.kinds == 2
        self.state.velocities[spray] += gravity * dt
        self.state.positions[spray] += self.state.velocities[spray] * dt
        self.state.positions[foam] += fluid_vel[foam] * dt
        self.state.lifetime[foam] -= dt
        drag = (fluid_vel[bubbles] - self.state.velocities[bubbles]) * self.options.drag
        self.state.velocities[bubbles] += (-self.options.buoyancy * gravity + drag) * dt
        self.state.positions[bubbles] += self.state.velocities[bubbles] * dt
        self.state.age += dt

    def _interpolate_velocity(self, tree: cKDTree, fluid_pos: np.ndarray, fluid_vel: np.ndarray, query: np.ndarray) -> np.ndarray:
        if query.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float32)
        radius = self.config.support_radius * self.options.velocity_radius_scale
        k = min(8, fluid_pos.shape[0])
        distances, indices = tree.query(query, k=k, distance_upper_bound=radius, workers=-1)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        valid = indices < fluid_pos.shape[0]
        safe = np.minimum(indices, fluid_pos.shape[0] - 1)
        weights = cubic_kernel(distances.astype(np.float32), radius) * valid
        totals = weights.sum(axis=1, keepdims=True)
        values = np.sum(fluid_vel[safe] * weights[..., None], axis=1)
        nearest = fluid_vel[safe[:, 0]]
        return np.where(totals > 1.0e-6, values / np.maximum(totals, 1.0e-6), nearest).astype(np.float32)

    def _spawn(self, frame: FluidFrame, potentials: WhitewaterPotentials) -> None:
        assert self._limits is not None
        trapped_limit, crest_limit, vorticity_limit, energy_limit = self._limits
        ita = np.clip(potentials.trapped_air / trapped_limit, 0.0, 1.0)
        iwc = np.clip(potentials.wave_crest / crest_limit, 0.0, 1.0)
        ivo = np.clip(potentials.vorticity / vorticity_limit, 0.0, 1.0)
        ike = np.clip(potentials.kinetic_energy / energy_limit, 0.0, 1.0)
        source = ike * (0.36 * ita + 0.34 * iwc + 0.30 * ivo)
        eligible = potentials.neighbor_count >= 15
        expected = self.options.whitewater_seed_rate * source * self.options.frame_dt
        counts = np.floor(expected).astype(np.int32)
        counts += self.rng.random(counts.shape[0]) < (expected - counts)
        counts = np.minimum(counts, self.options.max_spawn_per_particle)
        counts[~eligible] = 0
        source_idx = np.nonzero(counts > 0)[0]
        if source_idx.size == 0:
            return
        spawn_idx = np.repeat(source_idx, counts[source_idx])
        normals = potentials.normals[spawn_idx].copy()
        missing_normal = np.linalg.norm(normals, axis=1) <= 1.0e-6
        normals[missing_normal] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        positions, velocities = sample_diffuse_particles(
            self.rng,
            frame.positions[spawn_idx],
            frame.velocities[spawn_idx],
            normals,
            self.config.particle_radius * self.options.spawn_radius_scale,
            self.options.frame_dt,
            self.options.jitter_velocity_scale,
        )
        strength = np.maximum(ita[spawn_idx], iwc[spawn_idx])
        lifetime = self.options.foam_lifetime_min + strength * (self.options.foam_lifetime_max - self.options.foam_lifetime_min)
        self.state.positions = np.concatenate((self.state.positions, positions), axis=0)
        self.state.velocities = np.concatenate((self.state.velocities, velocities), axis=0)
        self.state.kinds = np.concatenate((self.state.kinds, np.ones(positions.shape[0], dtype=np.uint8)), axis=0)
        self.state.lifetime = np.concatenate((self.state.lifetime, lifetime.astype(np.float32)), axis=0)
        self.state.age = np.concatenate((self.state.age, np.zeros(positions.shape[0], dtype=np.float32)), axis=0)

    def _classify(self, tree: cKDTree, fluid_positions: np.ndarray) -> None:
        if self.state.positions.shape[0] == 0:
            return
        _, indices = tree.query(
            self.state.positions,
            k=min(self.options.whitewater_neighbors, fluid_positions.shape[0]),
            distance_upper_bound=self.config.support_radius,
            workers=-1,
        )
        if indices.ndim == 1:
            indices = indices[:, None]
        counts = np.sum(indices < fluid_positions.shape[0], axis=1)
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
        alive = ((self.state.kinds != 1) | (self.state.lifetime > 0.0)) & (self.state.age <= self.options.max_age)
        keep = inside & alive & np.isfinite(self.state.positions).all(axis=1)
        if self.state.positions.shape[0] > self.options.max_particles:
            age_order = np.argsort(self.state.age)
            cap = np.zeros(self.state.positions.shape[0], dtype=bool)
            cap[age_order[: self.options.max_particles]] = True
            keep &= cap
        indices = np.nonzero(keep)[0]
        self.state.positions = self.state.positions[indices]
        self.state.velocities = self.state.velocities[indices]
        self.state.kinds = self.state.kinds[indices]
        self.state.lifetime = self.state.lifetime[indices]
        self.state.age = self.state.age[indices]
