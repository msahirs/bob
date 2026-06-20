from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from ..runtime.config import DamBreakConfig
from .common import morton3_codes


def ceil_positive(value: float) -> int:
    whole = int(value)
    return whole if float(whole) == float(value) else whole + 1


def estimate_particle_count(config: DamBreakConfig) -> int:
    if config.fluid_counts is not None:
        nx, ny, nz = config.fluid_counts
        return int(nx) * int(ny) * int(nz)
    fluid_min = config.fluid_min if config.fluid_min is not None else config.domain_min
    fluid_max = config.fluid_max if config.fluid_max is not None else config.domain_max
    span = tuple(max(float(fluid_max[i]) - float(fluid_min[i]), 0.0) for i in range(3))
    return max(1, ceil_positive((span[0] / config.spacing) * (span[1] / config.spacing) * (span[2] / config.spacing)))


def lattice_cell_capacity(
    cell_size: float,
    spacing: float | tuple[float, float, float],
    configured_capacity: int,
    *,
    inclusive_endpoint_padding: bool = False,
) -> int:
    if isinstance(spacing, tuple):
        axis_spacing = tuple(float(v) for v in spacing)
    else:
        s = float(spacing)
        axis_spacing = (s, s, s)
    padding = 1 if inclusive_endpoint_padding else 0
    particles_per_axis = tuple(max(ceil_positive(float(cell_size) / s) + padding, 1) for s in axis_spacing)
    lattice_capacity = particles_per_axis[0] * particles_per_axis[1] * particles_per_axis[2]
    return max(int(configured_capacity), lattice_capacity)


def _axis_spacing(spacing: float | tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(spacing, (tuple, list)):
        return tuple(float(v) for v in spacing)  # type: ignore[return-value]
    s = float(spacing)
    return (s, s, s)


def deterministic_cell_capacity(
    cell_size: float,
    spacing: float | tuple[float, float, float],
    compression_safety: float,
) -> int:
    """Deterministic upper bound on particles in a grid cell of side ``cell_size``.

    A fluid sampled at ``spacing`` packs, at rest density, at most ``ceil(cell/spacing)+1``
    lattice planes per axis into a cell-aligned slab. ``compression_safety`` covers
    transient local compaction during violent flow. Because incompressible SPH cannot
    exceed close packing, this is a hard bound: fixed-shape cell tables sized to it never
    overflow (cf. CompactNSearch, which grows std::vectors instead).
    """
    sx, sy, sz = _axis_spacing(spacing)
    planes = tuple(ceil_positive(float(cell_size) / s) + 1 for s in (sx, sy, sz))
    rest_capacity = planes[0] * planes[1] * planes[2]
    return max(ceil_positive(compression_safety * rest_capacity), 1)


def deterministic_pairs_per_particle(
    cell_size: float,
    spacing: float | tuple[float, float, float],
    compression_safety: float,
) -> int:
    """Deterministic upper bound on stored neighbor pairs per particle.

    Bounds the particle centers inside the support sphere of radius ``cell_size`` at rest
    density (sphere volume / volume-per-particle). Using the full (undirected) count to
    size ``active_count * pairs`` already yields ~2x headroom over the unique i<j total;
    ``compression_safety`` adds margin for compaction so no pair is ever dropped.
    """
    sx, sy, sz = _axis_spacing(spacing)
    cell_volume = sx * sy * sz
    sphere_volume = (4.0 / 3.0) * 3.141592653589793 * float(cell_size) ** 3
    rest_neighbors = sphere_volume / max(cell_volume, 1.0e-30)
    return max(ceil_positive(compression_safety * rest_neighbors), 1)


def make_grid(
    config: DamBreakConfig,
    cell_size: float,
    max_particles_per_cell: int,
    cell_radius: int,
) -> "JaxSearchGrid":
    domain_min = tuple(float(v) for v in config.domain_min)
    domain_max = tuple(float(v) for v in config.domain_max)
    span = tuple(domain_max[i] - domain_min[i] for i in range(3))
    margin = float(cell_radius) * float(cell_size)
    alignment_offset = 0.25 * float(cell_size)
    origin = tuple(domain_min[i] - margin - alignment_offset for i in range(3))
    dims = tuple(max(ceil_positive((span[i] + 2.0 * margin) / cell_size), 1) for i in range(3))
    strides = (1, dims[0], dims[0] * dims[1])
    cell_count = dims[0] * dims[1] * dims[2]
    cell_id_lut = jnp.arange(cell_count, dtype=jnp.int32)
    cz = cell_id_lut // jnp.int32(dims[0] * dims[1])
    rem = cell_id_lut - cz * jnp.int32(dims[0] * dims[1])
    cy = rem // jnp.int32(dims[0])
    cx = rem - cy * jnp.int32(dims[0])
    cell_coords_lut = jnp.stack((cx, cy, cz), axis=1).astype(jnp.int32)
    full_offsets, full_cell_offsets, pair_offsets, pair_cell_offsets = build_neighbor_offsets(cell_radius, strides)
    return JaxSearchGrid(
        origin=jnp.asarray(origin),
        cell_size=float(cell_size),
        dims=jnp.asarray(dims, dtype=jnp.int32),
        strides=jnp.asarray(strides, dtype=jnp.int32),
        cell_count=cell_count,
        cell_coords_lut=cell_coords_lut,
        pair_neighbor_offsets=pair_offsets,
        pair_neighbor_cell_offsets=pair_cell_offsets,
        full_neighbor_offsets=full_offsets,
        full_neighbor_cell_offsets=full_cell_offsets,
        max_particles_per_cell=max_particles_per_cell,
        cell_radius=cell_radius,
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxSearchGrid:
    origin: jnp.ndarray
    cell_size: float
    dims: jnp.ndarray
    strides: jnp.ndarray
    cell_count: int
    cell_coords_lut: jnp.ndarray
    pair_neighbor_offsets: jnp.ndarray
    pair_neighbor_cell_offsets: jnp.ndarray
    full_neighbor_offsets: jnp.ndarray
    full_neighbor_cell_offsets: jnp.ndarray
    max_particles_per_cell: int
    cell_radius: int

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], tuple[float, int, int, int]]:
        return (
            (
                self.origin,
                self.dims,
                self.strides,
                self.cell_coords_lut,
                self.pair_neighbor_offsets,
                self.pair_neighbor_cell_offsets,
                self.full_neighbor_offsets,
                self.full_neighbor_cell_offsets,
            ),
            (
                self.cell_size,
                self.cell_count,
                self.max_particles_per_cell,
                self.cell_radius,
            ),
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[float, int, int, int],
        children: tuple[jax.Array, ...],
    ) -> "JaxSearchGrid":
        (
            origin,
            dims,
            strides,
            cell_coords_lut,
            pair_neighbor_offsets,
            pair_neighbor_cell_offsets,
            full_neighbor_offsets,
            full_neighbor_cell_offsets,
        ) = children
        cell_size, cell_count, max_particles_per_cell, cell_radius = aux_data
        return cls(
            origin=origin,
            cell_size=cell_size,
            dims=dims,
            strides=strides,
            cell_count=cell_count,
            cell_coords_lut=cell_coords_lut,
            pair_neighbor_offsets=pair_neighbor_offsets,
            pair_neighbor_cell_offsets=pair_neighbor_cell_offsets,
            full_neighbor_offsets=full_neighbor_offsets,
            full_neighbor_cell_offsets=full_neighbor_cell_offsets,
            max_particles_per_cell=max_particles_per_cell,
            cell_radius=cell_radius,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxCellOccupancy:
    cell_ids: jnp.ndarray
    active_cell_ids: jnp.ndarray
    active_cell_coords: jnp.ndarray
    counts: jnp.ndarray
    active_valid: jnp.ndarray
    overflow_count: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (
            (
                self.cell_ids,
                self.active_cell_ids,
                self.active_cell_coords,
                self.counts,
                self.active_valid,
                self.overflow_count,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "JaxCellOccupancy":
        del aux_data
        return cls(
            cell_ids=children[0],
            active_cell_ids=children[1],
            active_cell_coords=children[2],
            counts=children[3],
            active_valid=children[4],
            overflow_count=children[5],
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxCellTable:
    cell_ids: jnp.ndarray
    dense_cell_rows: jnp.ndarray
    dense_cell_counts: jnp.ndarray
    particle_ids: jnp.ndarray
    overflow_count: jnp.ndarray
    max_particles_per_cell: int

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], int]:
        return (
            (
                self.cell_ids,
                self.dense_cell_rows,
                self.dense_cell_counts,
                self.particle_ids,
                self.overflow_count,
            ),
            self.max_particles_per_cell,
        )

    @classmethod
    def tree_unflatten(cls, aux_data: int, children: tuple[jax.Array, ...]) -> "JaxCellTable":
        (
            cell_ids,
            dense_cell_rows,
            dense_cell_counts,
            particle_ids,
            overflow_count,
        ) = children
        return cls(
            cell_ids=cell_ids,
            dense_cell_rows=dense_cell_rows,
            dense_cell_counts=dense_cell_counts,
            particle_ids=particle_ids,
            overflow_count=overflow_count,
            max_particles_per_cell=aux_data,
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxPairCandidates:
    i: jnp.ndarray
    j: jnp.ndarray
    valid: jnp.ndarray
    overflow_count: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (self.i, self.j, self.valid, self.overflow_count), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "JaxPairCandidates":
        del aux_data
        return cls(i=children[0], j=children[1], valid=children[2], overflow_count=children[3])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxFluidPairCandidates:
    i: jnp.ndarray
    j: jnp.ndarray
    valid: jnp.ndarray
    displacements: jnp.ndarray
    dist2: jnp.ndarray
    overflow_count: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (
            self.i,
            self.j,
            self.valid,
            self.displacements,
            self.dist2,
            self.overflow_count,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "JaxFluidPairCandidates":
        del aux_data
        return cls(
            i=children[0],
            j=children[1],
            valid=children[2],
            displacements=children[3],
            dist2=children[4],
            overflow_count=children[5],
        )


def build_neighbor_offsets(
    cell_radius: int,
    strides: tuple[int, int, int],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    full_offsets: list[tuple[int, int, int]] = []
    full_cell_offsets: list[int] = []
    pair_offsets: list[tuple[int, int, int]] = []
    pair_cell_offsets: list[int] = []
    sx, sy, sz = strides
    for dz in range(-cell_radius, cell_radius + 1):
        for dy in range(-cell_radius, cell_radius + 1):
            for dx in range(-cell_radius, cell_radius + 1):
                cell_offset = dx * sx + dy * sy + dz * sz
                full_offsets.append((dx, dy, dz))
                full_cell_offsets.append(cell_offset)
                if cell_offset >= 0:
                    pair_offsets.append((dx, dy, dz))
                    pair_cell_offsets.append(cell_offset)
    return (
        jnp.asarray(full_offsets, dtype=jnp.int32),
        jnp.asarray(full_cell_offsets, dtype=jnp.int32),
        jnp.asarray(pair_offsets, dtype=jnp.int32),
        jnp.asarray(pair_cell_offsets, dtype=jnp.int32),
    )


@jax.jit
def cell_ids_to_coords(cell_ids: jnp.ndarray, dims: jnp.ndarray | tuple[int, int, int]) -> jnp.ndarray:
    nx = dims[0]
    nxy = dims[0] * dims[1]
    cz = cell_ids // nxy
    rem = cell_ids - cz * nxy
    cy = rem // nx
    cx = rem - cy * nx
    return jnp.stack((cx, cy, cz), axis=-1).astype(jnp.int32)


@jax.jit
def compute_cell_coords(grid: JaxSearchGrid, positions: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    coords = jnp.floor((positions - grid.origin[None, :]) / grid.cell_size).astype(jnp.int32)
    outside = jnp.any((coords < 0) | (coords >= grid.dims[None, :]), axis=1)
    coords = jnp.minimum(jnp.maximum(coords, 0), grid.dims[None, :] - 1)
    return coords, outside


@jax.jit
def compute_cell_ids(grid: JaxSearchGrid, positions: jnp.ndarray) -> jnp.ndarray:
    coords, _ = compute_cell_coords(grid, positions)
    return coords @ grid.strides


@jax.jit
def compute_zsort_order(grid: JaxSearchGrid, positions: jnp.ndarray) -> jnp.ndarray:
    cell_ids = compute_cell_ids(grid, positions)
    coords = grid.cell_coords_lut[cell_ids]
    return jnp.argsort(morton3_codes(coords), stable=True).astype(jnp.int32)


@partial(jax.jit, static_argnames=("active_count",))
def compute_zsort_order_masked(grid: JaxSearchGrid, positions: jnp.ndarray, active_count: int) -> jnp.ndarray:
    cell_ids = compute_cell_ids(grid, positions)
    coords = grid.cell_coords_lut[cell_ids]
    keys = morton3_codes(coords)
    active = jnp.arange(positions.shape[0], dtype=jnp.int32) < jnp.asarray(active_count, dtype=jnp.int32)
    keys = jnp.where(active, keys, jnp.asarray(jnp.iinfo(keys.dtype).max, dtype=keys.dtype))
    return jnp.argsort(keys, stable=True).astype(jnp.int32)


@partial(jax.jit, static_argnames=("particle_count",))
def compute_zsort_order_from_table(grid: JaxSearchGrid, table: JaxCellTable, particle_count: int) -> jnp.ndarray:
    del particle_count
    coords = grid.cell_coords_lut[table.cell_ids]
    return jnp.argsort(morton3_codes(coords), stable=True).astype(jnp.int32)


@partial(jax.jit, static_argnames=("max_particles_per_cell", "active_count"))
def build_cell_occupancy(
    grid: JaxSearchGrid,
    positions: jnp.ndarray,
    max_particles_per_cell: int,
    active_count: int | None = None,
) -> JaxCellOccupancy:
    particle_count = positions.shape[0]
    active_particle_count = particle_count if active_count is None else int(active_count)
    if active_particle_count == 0:
        return JaxCellOccupancy(
            cell_ids=jnp.empty(0, dtype=jnp.int32),
            active_cell_ids=jnp.zeros(1, dtype=jnp.int32),
            active_cell_coords=jnp.zeros((1, 3), dtype=jnp.int32),
            counts=jnp.zeros(1, dtype=jnp.int32),
            active_valid=jnp.zeros(1, dtype=bool),
            overflow_count=jnp.array(0, dtype=jnp.int32),
        )
    coords, outside_grid = compute_cell_coords(grid, positions)
    cell_ids = coords @ grid.strides
    particle_active = jnp.arange(particle_count, dtype=jnp.int32) < jnp.asarray(active_particle_count, dtype=jnp.int32)
    sortable_ids = jnp.where(particle_active & ~outside_grid, cell_ids, grid.cell_count)
    order = jnp.argsort(sortable_ids, stable=True)
    sorted_ids = sortable_ids[order]
    sorted_active = sorted_ids < grid.cell_count
    new_cell = jnp.concatenate(
        (
            sorted_active[:1],
            sorted_active[1:] & (sorted_ids[1:] != sorted_ids[:-1]),
        ),
        axis=0,
    )
    max_active_cells = max(min(active_particle_count, grid.cell_count), 1)
    active_slot = jnp.arange(max_active_cells, dtype=jnp.int32)
    active_starts = jnp.nonzero(new_cell, size=max_active_cells, fill_value=0)[0].astype(jnp.int32)
    active_count = jnp.sum(new_cell.astype(jnp.int32))
    active_valid = active_slot < active_count
    active_cell_ids = jnp.where(active_valid, sorted_ids[active_starts], 0).astype(jnp.int32)
    active_ends = jnp.searchsorted(sorted_ids, active_cell_ids, side="right")
    counts = jnp.where(active_valid, active_ends - active_starts, 0).astype(jnp.int32)
    active_cell_coords = cell_ids_to_coords(active_cell_ids, grid.dims)
    overflow_count = (
        jnp.sum(_overflow_excess(counts, max_particles_per_cell))
        + jnp.sum((particle_active & outside_grid).astype(jnp.int32))
    ).astype(jnp.int32)
    return JaxCellOccupancy(
        cell_ids=jnp.where(particle_active & ~outside_grid, cell_ids, 0).astype(jnp.int32),
        active_cell_ids=active_cell_ids,
        active_cell_coords=active_cell_coords,
        counts=counts,
        active_valid=active_valid,
        overflow_count=overflow_count,
    )


@partial(jax.jit, static_argnames=("max_particles_per_cell", "active_count"))
def build_cell_table(
    grid: JaxSearchGrid,
    positions: jnp.ndarray,
    max_particles_per_cell: int,
    active_count: int | None = None,
) -> JaxCellTable:
    particle_count = positions.shape[0]
    active_particle_count = particle_count if active_count is None else int(active_count)
    if active_particle_count == 0:
        cell_ids = jnp.empty(0, dtype=jnp.int32)
        dense_cell_rows = jnp.zeros(grid.cell_count, dtype=jnp.int32)
        dense_cell_counts = jnp.zeros(grid.cell_count, dtype=jnp.int32)
        overflow_count = jnp.array(0, dtype=jnp.int32)
        return JaxCellTable(
            cell_ids=cell_ids,
            dense_cell_rows=dense_cell_rows,
            dense_cell_counts=dense_cell_counts,
            particle_ids=jnp.full((1, max_particles_per_cell), -1, dtype=jnp.int32),
            overflow_count=overflow_count,
            max_particles_per_cell=max_particles_per_cell,
        )

    coords, outside_grid = compute_cell_coords(grid, positions)
    cell_ids = coords @ grid.strides
    particle_active = jnp.arange(particle_count, dtype=jnp.int32) < jnp.asarray(active_particle_count, dtype=jnp.int32)
    particle_valid = particle_active & ~outside_grid
    sortable_cell_ids = jnp.where(particle_valid, cell_ids, grid.cell_count)
    cell_counts = jnp.zeros(grid.cell_count, dtype=jnp.int32).at[
        jnp.where(particle_valid, cell_ids, 0)
    ].add(particle_valid.astype(jnp.int32))
    order = jnp.argsort(sortable_cell_ids, stable=True)
    sorted_cell_ids = sortable_cell_ids[order]
    sorted_active = sorted_cell_ids < grid.cell_count
    sorted_particle_ids = order.astype(jnp.int32)
    sorted_slots = jnp.arange(particle_count, dtype=jnp.int32)
    new_cell = jnp.concatenate(
        (
            sorted_active[:1],
            sorted_active[1:] & (sorted_cell_ids[1:] != sorted_cell_ids[:-1]),
        ),
        axis=0,
    )
    active_count = jnp.sum(new_cell.astype(jnp.int32))
    max_active_cells = max(min(active_particle_count, grid.cell_count), 1)
    active_slot = jnp.arange(max_active_cells, dtype=jnp.int32)
    active_starts = jnp.nonzero(new_cell, size=max_active_cells, fill_value=0)[0].astype(jnp.int32)
    active_valid = active_slot < active_count
    active_cell_ids = jnp.where(active_valid, sorted_cell_ids[active_starts], 0).astype(jnp.int32)
    active_counts = jnp.where(active_valid, cell_counts[active_cell_ids], 0).astype(jnp.int32)
    overflow_count = (
        jnp.sum(_overflow_excess(active_counts, max_particles_per_cell))
        + jnp.sum((particle_active & outside_grid).astype(jnp.int32))
    ).astype(jnp.int32)
    dense_cell_rows = jnp.zeros(grid.cell_count, dtype=jnp.int32).at[active_cell_ids].add(
        jnp.where(active_valid, active_slot, 0),
    )
    dense_cell_counts = jnp.zeros(grid.cell_count, dtype=jnp.int32).at[active_cell_ids].add(
        jnp.where(active_valid, active_counts, 0),
    )

    group_start_for_sorted = jnp.maximum.accumulate(jnp.where(new_cell, sorted_slots, 0))
    local_slot = sorted_slots - group_start_for_sorted
    active_row = jnp.cumsum(new_cell.astype(jnp.int32)) - 1
    keep = sorted_active & (local_slot < max_particles_per_cell)
    safe_row = jnp.minimum(active_row, max_active_cells - 1)
    safe_slot = jnp.minimum(local_slot, max_particles_per_cell - 1)
    packed_particle_ids = jnp.zeros((max_active_cells, max_particles_per_cell), dtype=jnp.int32).at[
        safe_row,
        safe_slot,
    ].add(jnp.where(keep, sorted_particle_ids + 1, 0))
    particle_ids = packed_particle_ids - 1
    return JaxCellTable(
        cell_ids=jnp.where(particle_active & ~outside_grid, cell_ids, 0).astype(jnp.int32),
        dense_cell_rows=dense_cell_rows,
        dense_cell_counts=dense_cell_counts,
        particle_ids=particle_ids,
        overflow_count=overflow_count,
        max_particles_per_cell=max_particles_per_cell,
    )


@partial(jax.jit, static_argnames=("max_particles_per_cell",))
def gather_cell_particles(
    table: JaxCellTable,
    query_cell_ids: jnp.ndarray,
    query_valid: jnp.ndarray,
    max_particles_per_cell: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if table.cell_ids.shape[0] == 0:
        shape = query_cell_ids.shape + (max_particles_per_cell,)
        return (
            jnp.zeros(shape, dtype=jnp.int32),
            jnp.zeros(shape, dtype=bool),
            jnp.zeros(query_cell_ids.shape, dtype=jnp.int32),
        )

    cell_rows = table.dense_cell_rows[query_cell_ids]
    counts = table.dense_cell_counts[query_cell_ids]
    slots = jnp.arange(max_particles_per_cell, dtype=jnp.int32)
    slot_valid = query_valid[..., None] & (slots < counts[..., None])
    particles = table.particle_ids[cell_rows]
    return particles.astype(jnp.int32), slot_valid, counts


@partial(jax.jit, static_argnames=("unique_self_cell_pairs",))
def _pair_candidates_from_cell_offsets(
    grid: JaxSearchGrid,
    table: JaxCellTable,
    owner_cell_ids: jnp.ndarray,
    neighbor_offsets: jnp.ndarray,
    neighbor_cell_offsets: jnp.ndarray,
    *,
    unique_self_cell_pairs: bool,
) -> JaxFluidPairCandidates:
    owner_count = owner_cell_ids.shape[0]
    if owner_count == 0:
        empty = jnp.zeros(0, dtype=jnp.int32)
        return JaxPairCandidates(i=empty, j=empty, valid=jnp.zeros(0, dtype=bool), overflow_count=table.overflow_count)

    owner_coords = cell_ids_to_coords(owner_cell_ids, grid.dims)
    query_coords = owner_coords[:, None, :] + neighbor_offsets[None, :, :]
    query_valid = jnp.all((query_coords >= 0) & (query_coords < grid.dims[None, None, :]), axis=2)
    safe_coords = jnp.minimum(jnp.maximum(query_coords, 0), grid.dims[None, None, :] - 1)
    query_cell_ids = (safe_coords * grid.strides[None, None, :]).sum(axis=2).astype(jnp.int32)
    particles, slot_valid, _ = gather_cell_particles(
        table,
        query_cell_ids,
        query_valid,
        table.max_particles_per_cell,
    )
    owners = jnp.arange(owner_count, dtype=jnp.int32)[:, None, None]
    same_cell = neighbor_cell_offsets[None, :, None] == 0
    if unique_self_cell_pairs:
        valid = slot_valid & jnp.where(same_cell, particles > owners, particles >= 0)
    else:
        valid = slot_valid & (particles >= 0)
    return JaxPairCandidates(
        i=jnp.broadcast_to(owners, particles.shape).reshape(-1).astype(jnp.int32),
        j=jnp.where(valid, particles, 0).reshape(-1).astype(jnp.int32),
        valid=valid.reshape(-1),
        overflow_count=table.overflow_count,
    )


@jax.jit
def build_fluid_pair_candidates_for_particles(
    grid: JaxSearchGrid,
    table: JaxCellTable,
    particle_cell_ids: jnp.ndarray,
) -> JaxPairCandidates:
    return _pair_candidates_from_cell_offsets(
        grid,
        table,
        particle_cell_ids,
        grid.pair_neighbor_offsets,
        grid.pair_neighbor_cell_offsets,
        unique_self_cell_pairs=True,
    )


@jax.jit
def build_boundary_pair_candidates_for_particles(
    grid: JaxSearchGrid,
    boundary_table: JaxCellTable,
    particle_cell_ids: jnp.ndarray,
) -> JaxPairCandidates:
    return _pair_candidates_from_cell_offsets(
        grid,
        boundary_table,
        particle_cell_ids,
        grid.full_neighbor_offsets,
        grid.full_neighbor_cell_offsets,
        unique_self_cell_pairs=False,
    )


@jax.jit
def safe_candidate_indices(candidates: JaxPairCandidates) -> tuple[jax.Array, jax.Array]:
    i = jnp.where(candidates.valid, candidates.i, 0).astype(jnp.int32)
    j = jnp.where(candidates.valid, candidates.j, 0).astype(jnp.int32)
    return i, j


def _overflow_excess(count: jax.Array, capacity: int) -> jax.Array:
    capacity_i = jnp.asarray(capacity, dtype=jnp.int32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    return jnp.maximum(count - capacity_i, zero_i).astype(jnp.int32)


@partial(jax.jit, static_argnames=("max_pairs",))
def compact_pair_candidates(candidates: JaxPairCandidates, max_pairs: int) -> JaxPairCandidates:
    valid_count = jnp.sum(candidates.valid.astype(jnp.int32))
    overflow_count = (candidates.overflow_count + _overflow_excess(valid_count, max_pairs)).astype(jnp.int32)
    packed_candidate_idx = jnp.nonzero(candidates.valid, size=max_pairs, fill_value=0)[0].astype(jnp.int32)
    slot = jnp.arange(max_pairs, dtype=jnp.int32)
    valid = slot < valid_count
    return JaxPairCandidates(
        i=jnp.where(valid, candidates.i[packed_candidate_idx], 0).astype(jnp.int32),
        j=jnp.where(valid, candidates.j[packed_candidate_idx], 0).astype(jnp.int32),
        valid=valid,
        overflow_count=overflow_count,
    )


def _build_fluid_pair_neighbors_for_owner_block(
    grid: JaxSearchGrid,
    positions: jnp.ndarray,
    table: JaxCellTable,
    owner_ids: jnp.ndarray,
    owner_cell_ids: jnp.ndarray,
    owner_valid: jnp.ndarray,
    support_radius: float,
    max_pairs_per_block: int,
    *,
    strict_radius: bool,
) -> JaxFluidPairCandidates:
    owner_count = owner_ids.shape[0]
    if owner_count == 0:
        return JaxFluidPairCandidates(
            i=jnp.zeros(max_pairs_per_block, dtype=jnp.int32),
            j=jnp.zeros(max_pairs_per_block, dtype=jnp.int32),
            valid=jnp.zeros(max_pairs_per_block, dtype=bool),
            displacements=jnp.zeros((max_pairs_per_block, positions.shape[-1]), dtype=positions.dtype),
            dist2=jnp.zeros(max_pairs_per_block, dtype=positions.dtype),
            overflow_count=table.overflow_count,
        )

    owner_coords = cell_ids_to_coords(owner_cell_ids, grid.dims)
    query_coords = owner_coords[:, None, :] + grid.pair_neighbor_offsets[None, :, :]
    query_valid = jnp.all((query_coords >= 0) & (query_coords < grid.dims[None, None, :]), axis=2)
    safe_coords = jnp.minimum(jnp.maximum(query_coords, 0), grid.dims[None, None, :] - 1)
    query_cell_ids = (safe_coords * grid.strides[None, None, :]).sum(axis=2).astype(jnp.int32)
    particles, slot_valid, _ = gather_cell_particles(
        table,
        query_cell_ids,
        query_valid,
        table.max_particles_per_cell,
    )

    owners = owner_ids[:, None, None]
    same_cell = grid.pair_neighbor_cell_offsets[None, :, None] == 0
    pair_valid = owner_valid[:, None, None] & slot_valid & jnp.where(same_cell, particles > owners, particles >= 0)
    safe_particles = jnp.where(pair_valid, particles, 0).astype(jnp.int32)
    displacements = positions[owner_ids, None, None, :] - positions[safe_particles]
    dist2 = jnp.sum(displacements * displacements, axis=3)
    h2 = support_radius * support_radius
    radius_valid = dist2 < h2 if strict_radius else dist2 <= h2
    candidate_valid = (pair_valid & radius_valid).reshape(-1)

    valid_count = jnp.sum(candidate_valid.astype(jnp.int32))
    overflow_count = (table.overflow_count + _overflow_excess(valid_count, max_pairs_per_block)).astype(jnp.int32)
    packed_candidate_idx = jnp.nonzero(candidate_valid, size=max_pairs_per_block, fill_value=0)[0].astype(jnp.int32)
    slot = jnp.arange(max_pairs_per_block, dtype=jnp.int32)
    valid = slot < valid_count

    slot_count = jnp.asarray(table.max_particles_per_cell, dtype=jnp.int32)
    offset_count = jnp.asarray(grid.pair_neighbor_offsets.shape[0], dtype=jnp.int32)
    owner_local = packed_candidate_idx // (offset_count * slot_count)
    owner = owner_ids[owner_local]
    neighbor = particles.reshape(-1)[packed_candidate_idx]
    packed_displacements = displacements.reshape((-1, positions.shape[-1]))[packed_candidate_idx]
    packed_dist2 = dist2.reshape(-1)[packed_candidate_idx]
    return JaxFluidPairCandidates(
        i=jnp.where(valid, owner, 0).astype(jnp.int32),
        j=jnp.where(valid, neighbor, 0).astype(jnp.int32),
        valid=valid,
        displacements=jnp.where(valid[:, None], packed_displacements, 0.0),
        dist2=jnp.where(valid, packed_dist2, 0.0),
        overflow_count=overflow_count,
    )


@partial(jax.jit, static_argnames=("max_pairs", "active_count", "strict_radius"))
def build_fluid_pair_neighbors_from_cell_stencil(
    grid: JaxSearchGrid,
    positions: jnp.ndarray,
    table: JaxCellTable,
    particle_cell_ids: jnp.ndarray,
    support_radius: float,
    max_pairs: int,
    active_count: int | None = None,
    *,
    strict_radius: bool,
) -> JaxPairCandidates:
    particle_count = positions.shape[0]
    active_particle_count = particle_count if active_count is None else int(active_count)
    if active_particle_count == 0:
        return JaxFluidPairCandidates(
            i=jnp.zeros(max_pairs, dtype=jnp.int32),
            j=jnp.zeros(max_pairs, dtype=jnp.int32),
            valid=jnp.zeros(max_pairs, dtype=bool),
            displacements=jnp.zeros((max_pairs, positions.shape[-1]), dtype=positions.dtype),
            dist2=jnp.zeros(max_pairs, dtype=positions.dtype),
            overflow_count=table.overflow_count,
        )

    mesh = jax.sharding.get_abstract_mesh()
    mesh_axis_sizes = dict(zip(mesh.axis_names, mesh.axis_sizes, strict=True))
    shard_count = mesh_axis_sizes.get("particle", 1)
    if shard_count == 1:
        return _build_fluid_pair_neighbors_for_owner_block(
            grid,
            positions,
            table,
            jnp.arange(active_particle_count, dtype=jnp.int32),
            particle_cell_ids[:active_particle_count],
            jnp.ones(active_particle_count, dtype=bool),
            support_radius,
            max_pairs,
            strict_radius=strict_radius,
        )

    owner_block_size = ceil_positive(active_particle_count / shard_count)
    owner_capacity = owner_block_size * shard_count
    local_pair_capacity = ceil_positive(max_pairs / shard_count)
    pair_capacity = local_pair_capacity * shard_count
    owner_ids = jnp.arange(owner_capacity, dtype=jnp.int32)
    owner_valid = owner_ids < jnp.asarray(active_particle_count, dtype=jnp.int32)
    safe_owner_ids = jnp.where(owner_valid, owner_ids, 0).astype(jnp.int32)
    owner_cell_ids = particle_cell_ids[safe_owner_ids]
    positions = jax.lax.with_sharding_constraint(positions, P("particle", None))
    particle_cell_ids = jax.lax.with_sharding_constraint(particle_cell_ids, P("particle"))
    owner_ids = jax.lax.with_sharding_constraint(safe_owner_ids, P("particle"))
    owner_cell_ids = jax.lax.with_sharding_constraint(owner_cell_ids, P("particle"))
    owner_valid = jax.lax.with_sharding_constraint(owner_valid, P("particle"))
    table = JaxCellTable(
        cell_ids=jax.lax.with_sharding_constraint(table.cell_ids, P("particle")),
        dense_cell_rows=jax.lax.with_sharding_constraint(table.dense_cell_rows, P()),
        dense_cell_counts=jax.lax.with_sharding_constraint(table.dense_cell_counts, P()),
        particle_ids=jax.lax.with_sharding_constraint(table.particle_ids, P()),
        overflow_count=table.overflow_count,
        max_particles_per_cell=table.max_particles_per_cell,
    )

    @jax.shard_map(
        in_specs=(P(), P(), P(), P("particle"), P("particle"), P("particle"), P()),
        out_specs=JaxFluidPairCandidates(P("particle"), P("particle"), P("particle"), P("particle", None), P("particle"), P()),
        axis_names={"particle"},
        check_vma=False,
    )
    def build_block_pairs(
        grid: JaxSearchGrid,
        positions: jnp.ndarray,
        table: JaxCellTable,
        owner_ids: jnp.ndarray,
        owner_cell_ids: jnp.ndarray,
        owner_valid: jnp.ndarray,
        support_radius: jnp.ndarray,
    ) -> JaxFluidPairCandidates:
        block_pairs = _build_fluid_pair_neighbors_for_owner_block(
            grid,
            positions,
            table,
            owner_ids,
            owner_cell_ids,
            owner_valid,
            support_radius,
            local_pair_capacity,
            strict_radius=strict_radius,
        )
        local_pair_overflow = block_pairs.overflow_count - table.overflow_count
        return JaxFluidPairCandidates(
            i=block_pairs.i,
            j=block_pairs.j,
            valid=block_pairs.valid,
            displacements=block_pairs.displacements,
            dist2=block_pairs.dist2,
            overflow_count=(table.overflow_count + jax.lax.psum(local_pair_overflow, "particle")).astype(jnp.int32),
        )

    sharded_pairs = build_block_pairs(
        grid,
        positions,
        table,
        owner_ids,
        owner_cell_ids,
        owner_valid,
        jnp.asarray(support_radius, dtype=positions.dtype),
    )
    return JaxFluidPairCandidates(
        i=sharded_pairs.i.reshape((pair_capacity,)),
        j=sharded_pairs.j.reshape((pair_capacity,)),
        valid=sharded_pairs.valid.reshape((pair_capacity,)),
        displacements=sharded_pairs.displacements.reshape((pair_capacity, positions.shape[-1])),
        dist2=sharded_pairs.dist2.reshape((pair_capacity,)),
        overflow_count=sharded_pairs.overflow_count,
    )


@partial(jax.jit, static_argnames=("owner_count",))
def scatter_owner_scalar(owner_count: int, owner: jax.Array, values: jax.Array) -> jax.Array:
    safe_owner = jnp.where((owner >= 0) & (owner < owner_count), owner, 0).astype(jnp.int32)
    return jnp.zeros(owner_count, dtype=values.dtype).at[safe_owner].add(values)


@partial(jax.jit, static_argnames=("owner_count",))
def scatter_owner_vector(owner_count: int, owner: jax.Array, values: jax.Array) -> jax.Array:
    safe_owner = jnp.where((owner >= 0) & (owner < owner_count), owner, 0).astype(jnp.int32)
    return jnp.zeros((owner_count, values.shape[-1]), dtype=values.dtype).at[safe_owner].add(values)


@partial(jax.jit, static_argnames=("owner_count",))
def scatter_pair_scalar(owner_count: int, i: jax.Array, j: jax.Array, values_i: jax.Array, values_j: jax.Array) -> jax.Array:
    return jax.ops.segment_sum(values_i, i, num_segments=owner_count) + jnp.zeros(owner_count, dtype=values_j.dtype).at[j].add(values_j)


@partial(jax.jit, static_argnames=("owner_count",))
def scatter_pair_vector(owner_count: int, i: jax.Array, j: jax.Array, values_i: jax.Array, values_j: jax.Array) -> jax.Array:
    return jax.ops.segment_sum(values_i, i, num_segments=owner_count) + jnp.zeros((owner_count, values_j.shape[-1]), dtype=values_j.dtype).at[j].add(values_j)


@partial(jax.jit, static_argnames=("owner_count",))
def scatter_fluid_scalar_precompute_sums(
    owner_count: int,
    i: jax.Array,
    j: jax.Array,
    kernel_values: jax.Array,
    volume_grad_norm2: jax.Array,
    mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    values_i = jnp.concatenate(
        (
            kernel_values[:, None],
            volume_grad_norm2[:, None],
            mask[:, None],
        ),
        axis=1,
    )
    values_j = jnp.concatenate(
        (
            kernel_values[:, None],
            volume_grad_norm2[:, None],
            mask[:, None],
        ),
        axis=1,
    )
    packed = jax.ops.segment_sum(values_i, i, num_segments=owner_count) + jnp.zeros(
        (owner_count, values_j.shape[-1]),
        dtype=values_j.dtype,
    ).at[j].add(values_j)
    return packed[:, 0], packed[:, 1], packed[:, 2]
