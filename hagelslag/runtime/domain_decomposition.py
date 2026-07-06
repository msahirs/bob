from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import log, prod
from typing import Iterable

from .jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax.numpy as jnp

from .mpi import MpiRuntime


Int3 = tuple[int, int, int]
Float3 = tuple[float, float, float]


def _as_float3(value: Iterable[float]) -> Float3:
    items = tuple(float(v) for v in value)
    if len(items) != 3:
        items = (0.0, 0.0, 0.0)
    return items


def _as_int3(value: Iterable[int]) -> Int3:
    items = tuple(max(int(v), 1) for v in value)
    if len(items) != 3:
        items = (1, 1, 1)
    return items


def _vec_add(a: Float3, b: Float3) -> Float3:
    return tuple(x + y for x, y in zip(a, b))


def _vec_sub(a: Float3, b: Float3) -> Float3:
    return tuple(x - y for x, y in zip(a, b))


def _vec_min(a: Float3, b: Float3) -> Float3:
    return tuple(min(x, y) for x, y in zip(a, b))


def _vec_max(a: Float3, b: Float3) -> Float3:
    return tuple(max(x, y) for x, y in zip(a, b))


def _partition_bounds(domain_min: Float3, span: Float3, partitions: Int3, index: Int3) -> tuple[Float3, Float3]:
    lower = tuple(domain_min[axis] + span[axis] * (index[axis] / partitions[axis]) for axis in range(3))
    upper = tuple(domain_min[axis] + span[axis] * ((index[axis] + 1) / partitions[axis]) for axis in range(3))
    return lower, upper


def _factor_triplets(size: int) -> list[Int3]:
    size = max(int(size), 1)
    triplets: list[Int3] = []
    for px in range(1, size + 1):
        if size % px:
            continue
        rest = size // px
        for py in range(1, rest + 1):
            if rest % py:
                continue
            triplets.append((px, py, rest // py))
    return triplets


def rank_to_index(rank: int, partitions: Int3) -> Int3:
    px, py, pz = _as_int3(partitions)
    rank = min(max(int(rank), 0), px * py * pz - 1)
    ix = rank % px
    iy = (rank // px) % py
    iz = rank // (px * py)
    return ix, iy, iz


def index_to_rank(index: Int3, partitions: Int3) -> int:
    px, py, pz = _as_int3(partitions)
    ix, iy, iz = (int(v) for v in index)
    ix = min(max(ix, 0), px - 1)
    iy = min(max(iy, 0), py - 1)
    iz = min(max(iz, 0), pz - 1)
    return ix + px * (iy + py * iz)


def _empty_fluid_partition_count(
    partitions: Int3,
    domain_min: Float3,
    domain_max: Float3,
    fluid_min: Float3 | None,
    fluid_max: Float3 | None,
) -> int:
    if fluid_min is None or fluid_max is None:
        return 0
    span = _vec_sub(domain_max, domain_min)
    empty = 0
    for ix, iy, iz in product(*(range(v) for v in partitions)):
        lower, upper = _partition_bounds(domain_min, span, partitions, (ix, iy, iz))
        overlap = all(fluid_max[axis] > lower[axis] and fluid_min[axis] < upper[axis] for axis in range(3))
        empty += int(not overlap)
    return empty


def choose_domain_partitions(
    rank_count: int,
    domain_span: Iterable[float],
    *,
    fluid_min: Iterable[float] | None = None,
    fluid_max: Iterable[float] | None = None,
    domain_min: Iterable[float] = (0.0, 0.0, 0.0),
) -> Int3:
    span = _as_float3(domain_span)
    dmin = _as_float3(domain_min)
    dmax = _vec_add(dmin, span)
    fmin = None if fluid_min is None else _as_float3(fluid_min)
    fmax = None if fluid_max is None else _as_float3(fluid_max)
    best: tuple[float, Int3] | None = None
    for parts in _factor_triplets(int(rank_count)):
        cell = tuple(max(span[axis] / parts[axis], 1.0e-12) for axis in range(3))
        geometric_mean = (cell[0] * cell[1] * cell[2]) ** (1.0 / 3.0)
        aspect_score = sum(log(v / geometric_mean) ** 2 for v in cell)
        empty_count = _empty_fluid_partition_count(parts, dmin, dmax, fmin, fmax)
        split_bias = sum((parts[axis] - 1.0) / max(span[axis], 1.0e-12) for axis in range(3))
        candidate = (empty_count * 1000.0 + aspect_score + 1.0e-3 * split_bias, parts)
        if best is None or candidate < best:
            best = candidate
    return (1, 1, 1) if best is None else best[1]


@dataclass(frozen=True, slots=True)
class DomainDecomposition:
    domain_min: Float3
    domain_max: Float3
    partitions: Int3
    rank: int
    rank_index: Int3
    bounds_min: Float3
    bounds_max: Float3
    halo_width: float

    @classmethod
    def from_config(cls, config, runtime: MpiRuntime | None = None) -> "DomainDecomposition":
        runtime = MpiRuntime.serial() if runtime is None else runtime
        domain_min = _as_float3(config.domain_min)
        domain_max = _as_float3(config.domain_max)
        span = _vec_sub(domain_max, domain_min)
        configured = getattr(config, "mpi_domain_partitions", None)
        if configured is None:
            partitions = choose_domain_partitions(
                max(int(runtime.size), 1),
                span,
                fluid_min=getattr(config, "fluid_min", None),
                fluid_max=getattr(config, "fluid_max", None),
                domain_min=domain_min,
            )
        else:
            partitions = _as_int3(configured)
        if prod(partitions) != max(int(runtime.size), 1):
            partitions = choose_domain_partitions(max(int(runtime.size), 1), span, domain_min=domain_min)

        support_radius = getattr(config, "support_radius", None)
        halo_width = getattr(config, "mpi_halo_width", None)
        if halo_width is None:
            halo_width = float(support_radius or 0.0)
        halo_width = max(float(halo_width), float(support_radius or 0.0))

        rank_index = rank_to_index(int(runtime.rank), partitions)
        bounds_min, bounds_max = _partition_bounds(domain_min, span, partitions, rank_index)
        return cls(
            domain_min=domain_min,
            domain_max=domain_max,
            partitions=partitions,
            rank=int(runtime.rank),
            rank_index=rank_index,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            halo_width=halo_width,
        )

    @property
    def size(self) -> int:
        return prod(self.partitions)

    def neighbor_rank(self, offset: Int3) -> int:
        idx = tuple(int(a) + int(b) for a, b in zip(self.rank_index, offset))
        if any(v < 0 or v >= self.partitions[axis] for axis, v in enumerate(idx)):
            return -1
        return index_to_rank(idx, self.partitions)

    def face_neighbor(self, axis: int, side: int) -> int:
        offset = [0, 0, 0]
        offset[int(axis)] = -1 if int(side) < 0 else 1
        return self.neighbor_rank(tuple(offset))

    def owned_mask(self, points) -> jnp.ndarray:
        pts = jnp.asarray(points)
        lower = jnp.asarray(self.bounds_min, dtype=pts.dtype)
        upper = jnp.asarray(self.bounds_max, dtype=pts.dtype)
        global_upper = jnp.asarray(self.domain_max, dtype=pts.dtype)
        rank_index = jnp.asarray(self.rank_index, dtype=jnp.int32)
        partitions = jnp.asarray(self.partitions, dtype=jnp.int32)
        is_global_upper = rank_index == (partitions - 1)
        ge_lower = pts >= lower
        lt_upper = jnp.where(is_global_upper, pts <= global_upper, pts < upper)
        return jnp.all(ge_lower & lt_upper, axis=-1)

    def halo_bounds(self) -> tuple[Float3, Float3]:
        expanded_min = tuple(v - self.halo_width for v in self.bounds_min)
        expanded_max = tuple(v + self.halo_width for v in self.bounds_max)
        return _vec_max(self.domain_min, expanded_min), _vec_min(self.domain_max, expanded_max)

    def halo_mask(self, points) -> jnp.ndarray:
        pts = jnp.asarray(points)
        lower, upper = self.halo_bounds()
        lower_arr = jnp.asarray(lower, dtype=pts.dtype)
        upper_arr = jnp.asarray(upper, dtype=pts.dtype)
        in_halo_box = jnp.all((pts >= lower_arr) & (pts <= upper_arr), axis=-1)
        return in_halo_box & ~self.owned_mask(pts)

    def send_mask_for_neighbor(self, points, neighbor_rank: int) -> jnp.ndarray:
        pts = jnp.asarray(points)
        if int(neighbor_rank) < 0:
            return jnp.zeros(pts.shape[:1], dtype=bool)
        neighbor_index = rank_to_index(int(neighbor_rank), self.partitions)
        mask = self.owned_mask(pts)
        lower = jnp.asarray(self.bounds_min, dtype=pts.dtype)
        upper = jnp.asarray(self.bounds_max, dtype=pts.dtype)
        for axis, (mine, theirs) in enumerate(zip(self.rank_index, neighbor_index)):
            if theirs < mine:
                mask = mask & (pts[:, axis] <= lower[axis] + self.halo_width)
            elif theirs > mine:
                mask = mask & (pts[:, axis] >= upper[axis] - self.halo_width)
        return mask

    def owner_indices(self, points) -> jnp.ndarray:
        pts = jnp.asarray(points)
        domain_min = jnp.asarray(self.domain_min, dtype=pts.dtype)
        domain_max = jnp.asarray(self.domain_max, dtype=pts.dtype)
        partitions = jnp.asarray(self.partitions, dtype=pts.dtype)
        scaled = (pts - domain_min) / (domain_max - domain_min) * partitions
        return jnp.clip(jnp.floor(scaled).astype(jnp.int32), 0, jnp.asarray(self.partitions, dtype=jnp.int32) - 1)

    def owner_ranks(self, points) -> jnp.ndarray:
        indices = self.owner_indices(points)
        px, py, _ = self.partitions
        return indices[:, 0] + px * (indices[:, 1] + py * indices[:, 2])
