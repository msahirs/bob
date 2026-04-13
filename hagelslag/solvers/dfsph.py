from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from ..boundaries.factory import create_boundary_model
from ..geometry.fluid_block import make_fluid_block
from ..runtime.config import DamBreakConfig
from ..runtime.state import SimulationState
from ..search.base import create_search_backend
from ..search.common import (
    build_compact_cell_index,
    build_neighbor_offsets,
    build_tree_grid,
    morton3_codes,
    normalize_backend_name,
)
from ..viscosity.standard import StandardViscosityModel
from .base import FluidSolver
from .kernels import cubic_kernel_gradient_and_value_array, cubic_kernel_value


def _segment_sum_scalar(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros(count, dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty])
    return out


def _segment_sum_vector(values: np.ndarray, ptr: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((count, values.shape[1] if values.ndim == 2 else 0), dtype=np.float64)
    if values.size == 0:
        return out
    counts = np.diff(ptr)
    nonempty = counts > 0
    out[nonempty] = np.add.reduceat(values, ptr[:-1][nonempty], axis=0)
    return out




def _build_pair_incidence(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    particle_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pair_i.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.zeros(particle_count + 1, dtype=np.int64),
        )
    owners = np.concatenate((pair_i, pair_j))
    pair_index = np.concatenate(
        (
            np.arange(pair_i.size, dtype=np.int32),
            np.arange(pair_i.size, dtype=np.int32),
        )
    )
    signs = np.concatenate(
        (
            np.ones(pair_i.size, dtype=np.float64),
            -np.ones(pair_i.size, dtype=np.float64),
        )
    )
    order = np.argsort(owners, kind="stable")
    counts = np.bincount(owners, minlength=particle_count).astype(np.int64, copy=False)
    ptr = np.empty(particle_count + 1, dtype=np.int64)
    ptr[0] = 0
    ptr[1:] = np.cumsum(counts)
    return pair_index[order], signs[order], ptr


def _pack_pairs_by_owner(
    owner: np.ndarray,
    neighbor: np.ndarray,
    owner_count: int,
    neighbor_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if owner.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.zeros(owner_count + 1, dtype=np.int64),
        )
    packed = coo_matrix(
        (np.ones(owner.shape[0], dtype=np.uint8), (owner, neighbor)),
        shape=(owner_count, neighbor_count),
    ).tocsr()
    ptr = packed.indptr.astype(np.int64, copy=False)
    counts = np.diff(ptr)
    owner_grouped = np.repeat(np.arange(owner_count, dtype=np.int32), counts)
    neighbor_grouped = packed.indices.astype(np.int32, copy=False)
    return owner_grouped, neighbor_grouped, ptr


def _build_cell_index(cell_ids: np.ndarray, cell_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.bincount(cell_ids, minlength=cell_count).astype(np.int64, copy=False) if cell_ids.size else np.zeros(cell_count, dtype=np.int64)
    ptr = np.empty(cell_count + 1, dtype=np.int64)
    ptr[0] = 0
    ptr[1:] = np.cumsum(counts)
    if cell_ids.size:
        order = np.argsort(cell_ids, kind="stable").astype(np.int32, copy=False)
    else:
        order = np.empty(0, dtype=np.int32)
    occupied = np.flatnonzero(counts).astype(np.int32, copy=False)
    return order, ptr, counts, occupied


def _build_compact_cell_index(
    cell_ids: np.ndarray,
    cell_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cell_ids.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.full(cell_count, -1, dtype=np.int32),
        )
    order = np.argsort(cell_ids, kind="stable").astype(np.int32, copy=False)
    sorted_ids = cell_ids[order]
    unique_ids, start_idx, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    unique_ids = unique_ids.astype(np.int32, copy=False)
    start_idx = start_idx.astype(np.int64, copy=False)
    counts = counts.astype(np.int64, copy=False)
    lookup = np.full(cell_count, -1, dtype=np.int32)
    lookup[unique_ids] = np.arange(unique_ids.size, dtype=np.int32)
    return order, unique_ids, start_idx, counts, lookup




def _cell_pair_indices(
    pos_a: np.ndarray,
    idx_a: np.ndarray,
    pos_b: np.ndarray,
    idx_b: np.ndarray,
    radius2: float,
    same_set: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if idx_a.size == 0 or idx_b.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    norm_a = np.einsum("ij,ij->i", pos_a, pos_a)
    norm_b = np.einsum("ij,ij->i", pos_b, pos_b)
    dist2 = norm_a[:, None] + norm_b[None, :] - 2.0 * (pos_a @ pos_b.T)
    np.maximum(dist2, 0.0, out=dist2)
    if same_set:
        mask = np.triu(dist2 <= radius2, k=1)
    else:
        mask = dist2 <= radius2
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return idx_a[rows], idx_b[cols]


def _query_pairs_to_candidates(
    owner_pos: np.ndarray,
    owner_idx: np.ndarray,
    candidate_pos: np.ndarray,
    candidate_idx: np.ndarray,
    radius2: float,
    *,
    exclude_self: bool,
    require_owner_lt: bool = False,
    block_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    if owner_idx.size == 0 or candidate_idx.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    candidate_pos_t = candidate_pos.T
    candidate_norm = np.einsum("ij,ij->i", candidate_pos, candidate_pos)
    owner_chunks: list[np.ndarray] = []
    neighbor_chunks: list[np.ndarray] = []

    total_pairs = owner_idx.size * candidate_idx.size
    if total_pairs <= 262144:
        owner_norm = np.einsum("ij,ij->i", owner_pos, owner_pos)
        dist2 = owner_norm[:, None] + candidate_norm[None, :] - 2.0 * (owner_pos @ candidate_pos_t)
        np.maximum(dist2, 0.0, out=dist2)
        mask = dist2 <= radius2
        if exclude_self:
            mask &= owner_idx[:, None] != candidate_idx[None, :]
        if require_owner_lt:
            mask &= owner_idx[:, None] < candidate_idx[None, :]
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return owner_idx[rows], candidate_idx[cols]

    for begin in range(0, owner_idx.size, block_size):
        end = min(begin + block_size, owner_idx.size)
        owner_pos_block = owner_pos[begin:end]
        owner_idx_block = owner_idx[begin:end]
        owner_norm = np.einsum("ij,ij->i", owner_pos_block, owner_pos_block)
        dist2 = owner_norm[:, None] + candidate_norm[None, :] - 2.0 * (owner_pos_block @ candidate_pos_t)
        np.maximum(dist2, 0.0, out=dist2)
        mask = dist2 <= radius2
        if exclude_self:
            mask &= owner_idx_block[:, None] != candidate_idx[None, :]
        if require_owner_lt:
            mask &= owner_idx_block[:, None] < candidate_idx[None, :]
        rows, cols = np.nonzero(mask)
        if rows.size:
            owner_chunks.append(owner_idx_block[rows])
            neighbor_chunks.append(candidate_idx[cols])

    if not owner_chunks:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return (
        np.concatenate(owner_chunks).astype(np.int32, copy=False),
        np.concatenate(neighbor_chunks).astype(np.int32, copy=False),
    )




def _expand_sorted_runs(
    sorted_indices: np.ndarray,
    sorted_positions: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if starts.size == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, 3), dtype=sorted_positions.dtype)

    counts64 = np.asarray(counts, dtype=np.int64)
    total = int(np.sum(counts64, dtype=np.int64))
    if total == 0:
        return np.empty(0, dtype=np.int32), np.empty((0, 3), dtype=sorted_positions.dtype)

    starts64 = np.asarray(starts, dtype=np.int64)
    segment_offsets = np.cumsum(counts64, dtype=np.int64) - counts64
    flat_idx = (
        np.repeat(starts64, counts64)
        + np.arange(total, dtype=np.int64)
        - np.repeat(segment_offsets, counts64)
    )
    return (
        sorted_indices[flat_idx].astype(np.int32, copy=False),
        sorted_positions[flat_idx],
    )


class DFSPHSolver(FluidSolver):
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        self._neighbor_backend = normalize_backend_name(self.config.neighbor_search_backend)
        self.search_backend = create_search_backend(self._neighbor_backend)
        self.viscosity_model = StandardViscosityModel()
        self._steps_per_z_sort = int(self.config.steps_per_z_sort)
        self._neighbor_search_counter = 0
        self.positions = make_fluid_block(config)
        self.velocities = np.zeros_like(self.positions)
        self.densities = np.full(self.positions.shape[0], config.density0, dtype=np.float64)
        self.pressure_accel = np.zeros_like(self.positions)
        self.factors = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.pressure_rho2 = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.pressure_rho2_v = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.positions.shape[0])
        self.boundary_positions = self.boundary_model.sample_positions
        self.boundary_volumes = self.boundary_model.sample_volumes
        self.boundary_velocities = np.zeros_like(self.boundary_positions)
        self.boundary_tree = cKDTree(self.boundary_positions) if self.boundary_positions.shape[0] else None
        self.grid_origin = np.asarray(config.domain_min, dtype=np.float64)
        span = np.asarray(config.domain_max, dtype=np.float64) - self.grid_origin
        if config.neighbor_cell_size_factor is None:
            if self._neighbor_backend == "compactnsearch":
                cell_size_factor = 2.0
            elif self._neighbor_backend == "treensearch":
                # TreeNSearch calibrates around 1.5h for the background grid.
                cell_size_factor = 1.5
            else:
                cell_size_factor = 1.0
        else:
            cell_size_factor = float(config.neighbor_cell_size_factor)
        self.cell_size = float(config.support_radius * cell_size_factor)
        self.neighbor_cell_radius = max(1, int(np.ceil(config.support_radius / self.cell_size)))
        self.grid_dims = np.maximum(np.ceil(span / self.cell_size).astype(np.int32) + 1, 1)
        self.grid_strides = np.array(
            [
                1,
                int(self.grid_dims[0]),
                int(self.grid_dims[0]) * int(self.grid_dims[1]),
            ],
            dtype=np.int64,
        )
        (
            self._full_neighbor_offsets,
            self._full_neighbor_cell_offsets,
            self._fluid_neighbor_offsets,
            self._fluid_neighbor_cell_offsets,
        ) = build_neighbor_offsets(self.neighbor_cell_radius, self.grid_strides)
        self.grid_cell_count = int(np.prod(self.grid_dims, dtype=np.int64))
        self._grid_dims64 = self.grid_dims.astype(np.int64)
        (
            self._tree_grid_origin,
            self._tree_grid_top,
            self._tree_grid_dims,
        ) = build_tree_grid(
            np.asarray(config.domain_min, dtype=np.float64),
            np.asarray(config.domain_max, dtype=np.float64),
            self.cell_size,
        )
        self._tree_grid_strides = np.array(
            [
                1,
                int(self._tree_grid_dims[0]),
                int(self._tree_grid_dims[0]) * int(self._tree_grid_dims[1]),
            ],
            dtype=np.int64,
        )
        self._tree_grid_dims64 = self._tree_grid_dims.astype(np.int64)
        self._tree_grid_cell_count = int(np.prod(self._tree_grid_dims, dtype=np.int64))
        self._tree_recursion_cap = int(self.config.tree_nsearch_recursion_cap)
        if self._neighbor_backend == "grid":
            (
                self.boundary_grid_indices,
                self.boundary_grid_ptr,
                self.boundary_grid_counts,
                self.boundary_occupied_cells,
            ) = self._build_static_boundary_grid()
        else:
            self.boundary_grid_indices = np.empty(0, dtype=np.int32)
            self.boundary_grid_ptr = np.zeros(self.grid_cell_count + 1, dtype=np.int64)
            self.boundary_grid_counts = np.zeros(self.grid_cell_count, dtype=np.int64)
            self.boundary_occupied_cells = np.empty(0, dtype=np.int32)
        if self._neighbor_backend == "compactnsearch":
            (
                self._compact_boundary_order,
                self._compact_boundary_cells,
                self._compact_boundary_starts,
                self._compact_boundary_counts,
                self._compact_boundary_lookup,
            ) = self._build_static_boundary_compact_index()
        else:
            self._compact_boundary_order = np.empty(0, dtype=np.int32)
            self._compact_boundary_cells = np.empty(0, dtype=np.int32)
            self._compact_boundary_starts = np.empty(0, dtype=np.int64)
            self._compact_boundary_counts = np.empty(0, dtype=np.int64)
            self._compact_boundary_lookup = np.full(self.grid_cell_count, -1, dtype=np.int32)
        if self._neighbor_backend == "treensearch":
            (
                self._tree_boundary_order,
                self._tree_boundary_cells,
                self._tree_boundary_starts,
                self._tree_boundary_counts,
                _,
            ) = self._build_static_boundary_tree_index()
            self._tree_boundary_cell_coords = self._tree_cell_ids_to_coords(self._tree_boundary_cells)
            self._tree_boundary_sorted_positions = self.boundary_positions[self._tree_boundary_order]
            self._tree_boundary_sorted_positions32 = self._tree_boundary_sorted_positions.astype(np.float32, copy=True)
        else:
            self._tree_boundary_order = np.empty(0, dtype=np.int32)
            self._tree_boundary_cells = np.empty(0, dtype=np.int32)
            self._tree_boundary_starts = np.empty(0, dtype=np.int64)
            self._tree_boundary_counts = np.empty(0, dtype=np.int64)
            self._tree_boundary_cell_coords = np.empty((0, 3), dtype=np.int64)
            self._tree_boundary_sorted_positions = np.empty((0, 3), dtype=np.float64)
            self._tree_boundary_sorted_positions32 = np.empty((0, 3), dtype=np.float32)
        self.dt = config.dt
        self._fluid_pair_capacity = 0
        self.fluid_i = np.empty(0, dtype=np.int32)
        self.fluid_j = np.empty(0, dtype=np.int32)
        self._fluid_i_buf = np.empty(0, dtype=np.int32)
        self._fluid_j_buf = np.empty(0, dtype=np.int32)
        self._fluid_displacements_buf = np.empty((0, 3), dtype=np.float64)
        self._fluid_gradients_buf = np.empty((0, 3), dtype=np.float64)
        self._fluid_kernel_values_buf = np.empty(0, dtype=np.float64)
        self._fluid_dist2_buf = np.empty(0, dtype=np.float64)
        self._fluid_visc_scales_buf = np.empty(0, dtype=np.float64)
        self._fluid_pair_scalar_buf = np.empty(0, dtype=np.float64)
        self.fluid_pair_index = np.empty(0, dtype=np.int32)
        self.fluid_pair_sign = np.empty(0, dtype=np.float64)
        self.fluid_pair_ptr = np.zeros(self.positions.shape[0] + 1, dtype=np.int64)
        self._fluid_inc_scalar_buf = np.empty(0, dtype=np.float64)
        self._fluid_inc_vector_buf = np.empty((0, 3), dtype=np.float64)
        self.boundary_owner = np.empty(0, dtype=np.int32)
        self.boundary_neighbor = np.empty(0, dtype=np.int32)
        self._boundary_pair_capacity = 0
        self._boundary_owner_buf = np.empty(0, dtype=np.int32)
        self._boundary_neighbor_buf = np.empty(0, dtype=np.int32)
        self._boundary_displacements_buf = np.empty((0, 3), dtype=np.float64)
        self._boundary_gradients_buf = np.empty((0, 3), dtype=np.float64)
        self._boundary_kernel_values_buf = np.empty(0, dtype=np.float64)
        self._boundary_dist2_buf = np.empty(0, dtype=np.float64)
        self._boundary_visc_scales_buf = np.empty(0, dtype=np.float64)
        self._boundary_pair_velocity_buf = np.empty((0, 3), dtype=np.float64)
        self.boundary_ptr = np.zeros(self.positions.shape[0] + 1, dtype=np.int64)
        self.boundary_virtual_positions = np.empty((0, 3), dtype=np.float64)
        self.boundary_virtual_volumes = np.empty(0, dtype=np.float64)
        self.boundary_pair_velocities = np.empty((0, 3), dtype=np.float64)
        self.fluid_displacements = np.empty((0, 3), dtype=np.float64)
        self.boundary_displacements = np.empty((0, 3), dtype=np.float64)
        self.fluid_gradients = np.empty((0, 3), dtype=np.float64)
        self.boundary_gradients = np.empty((0, 3), dtype=np.float64)
        self.fluid_kernel_values = np.empty(0, dtype=np.float64)
        self.boundary_kernel_values = np.empty(0, dtype=np.float64)
        self.fluid_dist2 = np.empty(0, dtype=np.float64)
        self.boundary_dist2 = np.empty(0, dtype=np.float64)
        self.fluid_visc_scales = np.empty(0, dtype=np.float64)
        self.boundary_visc_scales = np.empty(0, dtype=np.float64)
        self.fluid_grad_sum = np.zeros((self.positions.shape[0], 3), dtype=np.float64)
        self.boundary_grad_sum = np.zeros((self.positions.shape[0], 3), dtype=np.float64)
        self.fluid_grad_sq_sum = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.boundary_kernel_weighted_sum = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.boundary_velocity_grad_sum = np.zeros(self.positions.shape[0], dtype=np.float64)
        self._fluid_density_sum = np.zeros(self.positions.shape[0], dtype=np.float64)
        self._fluid_scalar_work = np.zeros(self.positions.shape[0], dtype=np.float64)
        self._fluid_vector_work = np.zeros((self.positions.shape[0], 3), dtype=np.float64)
        self.total_neighbor_counts = np.zeros(self.positions.shape[0], dtype=np.int64)
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}

    def _compute_cell_coords(self, positions: np.ndarray) -> np.ndarray:
        coords = np.floor((positions - self.grid_origin) / self.cell_size).astype(np.int32, copy=False)
        return np.clip(coords, 0, self.grid_dims - 1)

    def _compute_cell_ids(self, positions: np.ndarray) -> np.ndarray:
        coords = self._compute_cell_coords(positions)
        return (coords @ self.grid_strides).astype(np.int32, copy=False)

    def _compute_tree_cell_coords(self, positions: np.ndarray) -> np.ndarray:
        coords = np.floor((positions - self._tree_grid_origin) / self.cell_size).astype(np.int32, copy=False)
        return np.clip(coords, 0, self._tree_grid_dims - 1)

    def _compute_tree_cell_ids(self, positions: np.ndarray) -> np.ndarray:
        coords = self._compute_tree_cell_coords(positions)
        return (coords @ self._tree_grid_strides).astype(np.int32, copy=False)

    def _build_static_boundary_grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        boundary_cell_ids = self._compute_cell_ids(self.boundary_positions)
        return _build_cell_index(boundary_cell_ids, self.grid_cell_count)

    def _build_static_boundary_compact_index(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        boundary_cell_ids = self._compute_cell_ids(self.boundary_positions)
        return _build_compact_cell_index(boundary_cell_ids, self.grid_cell_count)

    def _build_static_boundary_tree_index(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        boundary_cell_ids = self._compute_tree_cell_ids(self.boundary_positions)
        return _build_compact_cell_index(boundary_cell_ids, self._tree_grid_cell_count)

    def _cell_ids_to_coords(self, cell_ids: np.ndarray) -> np.ndarray:
        cell_ids64 = np.asarray(cell_ids, dtype=np.int64)
        nx = int(self.grid_dims[0])
        nxy = int(self.grid_dims[0]) * int(self.grid_dims[1])
        cz = cell_ids64 // nxy
        rem = cell_ids64 - cz * nxy
        cy = rem // nx
        cx = rem - cy * nx
        return np.column_stack((cx, cy, cz)).astype(np.int64, copy=False)

    def _tree_cell_ids_to_coords(self, cell_ids: np.ndarray) -> np.ndarray:
        cell_ids64 = np.asarray(cell_ids, dtype=np.int64)
        nx = int(self._tree_grid_dims[0])
        nxy = int(self._tree_grid_dims[0]) * int(self._tree_grid_dims[1])
        cz = cell_ids64 // nxy
        rem = cell_ids64 - cz * nxy
        cy = rem // nx
        cx = rem - cy * nx
        return np.column_stack((cx, cy, cz)).astype(np.int64, copy=False)

    def _lookup_neighbor_cells(
        self,
        cell_ids: np.ndarray,
        neighbor_offsets: np.ndarray,
        neighbor_cell_offsets: np.ndarray,
        lookup: np.ndarray,
    ) -> np.ndarray:
        if cell_ids.size == 0:
            return np.empty((0, neighbor_cell_offsets.size), dtype=np.int32)

        coords = self._cell_ids_to_coords(cell_ids)
        candidate_coords = coords[:, None, :] + neighbor_offsets[None, :, :]
        valid = np.logical_and(candidate_coords >= 0, candidate_coords < self._grid_dims64[None, None, :]).all(axis=2)
        result = np.full(valid.shape, -1, dtype=np.int32)
        if not np.any(valid):
            return result

        candidate_cell_ids = cell_ids.astype(np.int64, copy=False)[:, None] + neighbor_cell_offsets[None, :]
        result[valid] = lookup[candidate_cell_ids[valid]]
        return result

    def _reorder_fluid_particles(self, order: np.ndarray) -> None:
        if order.size == 0:
            return
        canonical = np.arange(order.size, dtype=order.dtype)
        if np.array_equal(order, canonical):
            return
        order = np.asarray(order, dtype=np.intp)

        vector_attrs = (
            "positions",
            "velocities",
            "pressure_accel",
            "fluid_grad_sum",
            "boundary_grad_sum",
            "_fluid_vector_work",
        )
        scalar_attrs = (
            "densities",
            "factors",
            "pressure_rho2",
            "pressure_rho2_v",
            "fluid_grad_sq_sum",
            "boundary_kernel_weighted_sum",
            "_fluid_density_sum",
            "_fluid_scalar_work",
            "total_neighbor_counts",
        )

        for name in vector_attrs:
            setattr(self, name, np.take(getattr(self, name), order, axis=0))
        for name in scalar_attrs:
            setattr(self, name, np.take(getattr(self, name), order, axis=0))

        count = self.positions.shape[0]
        self.fluid_pair_ptr = np.zeros(count + 1, dtype=np.int64)
        self.boundary_ptr = np.zeros(count + 1, dtype=np.int64)

    def _perform_z_sort(self) -> None:
        if self._steps_per_z_sort <= 0 or self.positions.shape[0] == 0:
            return
        if self._neighbor_backend == "treensearch":
            coords = self._compute_tree_cell_coords(self.positions)
        else:
            coords = self._compute_cell_coords(self.positions)
        codes = morton3_codes(coords)
        order = np.argsort(codes, kind="stable")
        self._reorder_fluid_particles(order)

    def _ensure_fluid_pair_capacity(self, needed: int) -> None:
        if needed <= self._fluid_pair_capacity:
            return
        new_capacity = max(needed, max(16, 2 * self._fluid_pair_capacity))
        self._fluid_i_buf = np.empty(new_capacity, dtype=np.int32)
        self._fluid_j_buf = np.empty(new_capacity, dtype=np.int32)
        self._fluid_displacements_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self._fluid_gradients_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self._fluid_kernel_values_buf = np.empty(new_capacity, dtype=np.float64)
        self._fluid_dist2_buf = np.empty(new_capacity, dtype=np.float64)
        self._fluid_visc_scales_buf = np.empty(new_capacity, dtype=np.float64)
        self._fluid_pair_scalar_buf = np.empty(new_capacity, dtype=np.float64)
        self._fluid_inc_scalar_buf = np.empty(2 * new_capacity, dtype=np.float64)
        self._fluid_inc_vector_buf = np.empty((2 * new_capacity, 3), dtype=np.float64)
        self._fluid_pair_capacity = new_capacity

    def _ensure_boundary_pair_capacity(self, needed: int) -> None:
        if needed <= self._boundary_pair_capacity:
            return
        new_capacity = max(needed, max(16, 2 * self._boundary_pair_capacity))
        self._boundary_owner_buf = np.empty(new_capacity, dtype=np.int32)
        self._boundary_neighbor_buf = np.empty(new_capacity, dtype=np.int32)
        self._boundary_displacements_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self._boundary_gradients_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self._boundary_kernel_values_buf = np.empty(new_capacity, dtype=np.float64)
        self._boundary_dist2_buf = np.empty(new_capacity, dtype=np.float64)
        self._boundary_visc_scales_buf = np.empty(new_capacity, dtype=np.float64)
        self._boundary_pair_velocity_buf = np.empty((new_capacity, 3), dtype=np.float64)
        self._boundary_pair_capacity = new_capacity

    def _reduce_fluid_scalar_symmetric(self, values: np.ndarray, out: np.ndarray) -> np.ndarray:
        out.fill(0.0)
        if values.size == 0:
            return out
        ordered = self._fluid_inc_scalar_buf[: self.fluid_pair_index.size]
        np.take(values, self.fluid_pair_index, out=ordered)
        counts = np.diff(self.fluid_pair_ptr)
        nonempty = counts > 0
        out[nonempty] = np.add.reduceat(ordered, self.fluid_pair_ptr[:-1][nonempty])
        return out

    def _reduce_fluid_vector_antisymmetric(self, values: np.ndarray, out: np.ndarray) -> np.ndarray:
        out.fill(0.0)
        if values.size == 0:
            return out
        ordered = self._fluid_inc_vector_buf[: self.fluid_pair_index.size]
        np.take(values, self.fluid_pair_index, axis=0, out=ordered)
        ordered *= self.fluid_pair_sign[:, None]
        counts = np.diff(self.fluid_pair_ptr)
        nonempty = counts > 0
        out[nonempty] = np.add.reduceat(ordered, self.fluid_pair_ptr[:-1][nonempty], axis=0)
        return out

    def _find_neighbors_grid(self) -> None:
        radius2 = np.float32(self.config.support_radius * self.config.support_radius)
        fluid_cell_ids = self._compute_cell_ids(self.positions)
        fluid_grid_indices, fluid_grid_ptr, fluid_grid_counts, occupied_cells = _build_cell_index(fluid_cell_ids, self.grid_cell_count)

        fluid_pair_owner_chunks: list[np.ndarray] = []
        fluid_pair_neighbor_chunks: list[np.ndarray] = []
        boundary_pair_owner_chunks: list[np.ndarray] = []
        boundary_pair_neighbor_chunks: list[np.ndarray] = []

        cell_radius = self.neighbor_cell_radius
        nx = int(self.grid_dims[0])
        nxy = int(self.grid_dims[0]) * int(self.grid_dims[1])

        for cell_id in occupied_cells:
            cell_start = fluid_grid_ptr[cell_id]
            cell_end = fluid_grid_ptr[cell_id + 1]
            fluid_idx_a = fluid_grid_indices[cell_start:cell_end]
            pos_a = self.positions[fluid_idx_a]

            cell_id_int = int(cell_id)
            cz = cell_id_int // nxy
            rem = cell_id_int - cz * nxy
            cy = rem // nx
            cx = rem - cy * nx

            for dz in range(-cell_radius, cell_radius + 1):
                nz = cz + dz
                if nz < 0 or nz >= int(self.grid_dims[2]):
                    continue
                for dy in range(-cell_radius, cell_radius + 1):
                    ny = cy + dy
                    if ny < 0 or ny >= int(self.grid_dims[1]):
                        continue
                    for dx in range(-cell_radius, cell_radius + 1):
                        nx_cell = cx + dx
                        if nx_cell < 0 or nx_cell >= int(self.grid_dims[0]):
                            continue
                        neighbor_cell_id = cell_id_int + dx + dy * nx + dz * nxy
                        if fluid_grid_counts[neighbor_cell_id] > 0 and neighbor_cell_id >= cell_id_int:
                            neigh_start = fluid_grid_ptr[neighbor_cell_id]
                            neigh_end = fluid_grid_ptr[neighbor_cell_id + 1]
                            fluid_idx_b = fluid_grid_indices[neigh_start:neigh_end]
                            same_cell = neighbor_cell_id == cell_id_int
                            owner, neighbor = _cell_pair_indices(
                                pos_a,
                                fluid_idx_a,
                                self.positions[fluid_idx_b],
                                fluid_idx_b,
                                radius2,
                                same_set=same_cell,
                            )
                            if owner.size:
                                fluid_pair_owner_chunks.append(owner)
                                fluid_pair_neighbor_chunks.append(neighbor)

                        if self.boundary_grid_counts[neighbor_cell_id] > 0:
                            neigh_start = self.boundary_grid_ptr[neighbor_cell_id]
                            neigh_end = self.boundary_grid_ptr[neighbor_cell_id + 1]
                            boundary_idx = self.boundary_grid_indices[neigh_start:neigh_end]
                            owner, neighbor = _cell_pair_indices(
                                pos_a,
                                fluid_idx_a,
                                self.boundary_positions[boundary_idx],
                                boundary_idx,
                                radius2,
                                same_set=False,
                            )
                            if owner.size:
                                boundary_pair_owner_chunks.append(owner)
                                boundary_pair_neighbor_chunks.append(neighbor)

        if fluid_pair_owner_chunks:
            fluid_pairs = np.column_stack(
                (
                    np.concatenate(fluid_pair_owner_chunks),
                    np.concatenate(fluid_pair_neighbor_chunks),
                )
            ).astype(np.int32, copy=False)
        else:
            fluid_pairs = np.empty((0, 2), dtype=np.int32)

        if boundary_pair_owner_chunks:
            boundary_owner = np.concatenate(boundary_pair_owner_chunks).astype(np.int32, copy=False)
            boundary_neighbor = np.concatenate(boundary_pair_neighbor_chunks).astype(np.int32, copy=False)
        else:
            boundary_owner = np.empty(0, dtype=np.int32)
            boundary_neighbor = np.empty(0, dtype=np.int32)

        self._precompute_neighbor_data(fluid_pairs, boundary_owner, boundary_neighbor)

    def _find_neighbors_compact(self) -> None:
        if self._steps_per_z_sort > 0 and (self._neighbor_search_counter % self._steps_per_z_sort == 0):
            self._perform_z_sort()
        self._neighbor_search_counter += 1

        radius2 = self.config.support_radius * self.config.support_radius
        fluid_cell_ids = self._compute_cell_ids(self.positions)
        (
            fluid_order,
            fluid_cells,
            fluid_starts,
            fluid_counts,
            fluid_lookup,
        ) = _build_compact_cell_index(fluid_cell_ids, self.grid_cell_count)

        fluid_neighbor_lookup = self._lookup_neighbor_cells(
            fluid_cells,
            self._fluid_neighbor_offsets,
            self._fluid_neighbor_cell_offsets,
            fluid_lookup,
        )
        boundary_neighbor_lookup = self._lookup_neighbor_cells(
            fluid_cells,
            self._full_neighbor_offsets,
            self._full_neighbor_cell_offsets,
            self._compact_boundary_lookup,
        )

        fluid_pair_owner_chunks: list[np.ndarray] = []
        fluid_pair_neighbor_chunks: list[np.ndarray] = []
        boundary_pair_owner_chunks: list[np.ndarray] = []
        boundary_pair_neighbor_chunks: list[np.ndarray] = []

        for idx in range(fluid_cells.size):
            cell_start = int(fluid_starts[idx])
            cell_end = cell_start + int(fluid_counts[idx])
            fluid_idx_a = fluid_order[cell_start:cell_end]
            pos_a = self.positions[fluid_idx_a]

            fluid_neighbors = fluid_neighbor_lookup[idx]
            for neighbor_idx in fluid_neighbors[fluid_neighbors >= 0]:
                neigh_start = int(fluid_starts[neighbor_idx])
                neigh_end = neigh_start + int(fluid_counts[neighbor_idx])
                fluid_idx_b = fluid_order[neigh_start:neigh_end]
                same_cell = neighbor_idx == idx
                owner, neighbor = _cell_pair_indices(
                    pos_a,
                    fluid_idx_a,
                    self.positions[fluid_idx_b],
                    fluid_idx_b,
                    radius2,
                    same_set=same_cell,
                )
                if owner.size:
                    fluid_pair_owner_chunks.append(owner)
                    fluid_pair_neighbor_chunks.append(neighbor)

            boundary_neighbors = boundary_neighbor_lookup[idx]
            for neighbor_idx in boundary_neighbors[boundary_neighbors >= 0]:
                neigh_start = int(self._compact_boundary_starts[neighbor_idx])
                neigh_end = neigh_start + int(self._compact_boundary_counts[neighbor_idx])
                boundary_idx = self._compact_boundary_order[neigh_start:neigh_end]
                owner, neighbor = _cell_pair_indices(
                    pos_a,
                    fluid_idx_a,
                    self.boundary_positions[boundary_idx],
                    boundary_idx,
                    radius2,
                    same_set=False,
                )
                if owner.size:
                    boundary_pair_owner_chunks.append(owner)
                    boundary_pair_neighbor_chunks.append(neighbor)

        if fluid_pair_owner_chunks:
            fluid_pairs = np.column_stack(
                (
                    np.concatenate(fluid_pair_owner_chunks),
                    np.concatenate(fluid_pair_neighbor_chunks),
                )
            ).astype(np.int32, copy=False)
        else:
            fluid_pairs = np.empty((0, 2), dtype=np.int32)

        if boundary_pair_owner_chunks:
            boundary_owner = np.concatenate(boundary_pair_owner_chunks).astype(np.int32, copy=False)
            boundary_neighbor = np.concatenate(boundary_pair_neighbor_chunks).astype(np.int32, copy=False)
        else:
            boundary_owner = np.empty(0, dtype=np.int32)
            boundary_neighbor = np.empty(0, dtype=np.int32)

        self._precompute_neighbor_data(fluid_pairs, boundary_owner, boundary_neighbor)

    def _build_tree_leaves(
        self,
        cell_coords: np.ndarray,
        cell_counts: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        leaves: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if cell_coords.shape[0] == 0:
            return leaves

        root_bottom = np.zeros(3, dtype=np.int64)
        root_top = self._tree_grid_dims64.copy()
        stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (root_bottom, root_top, np.arange(cell_coords.shape[0], dtype=np.int32))
        ]

        ghost_cells = max(1, int(np.ceil(self.config.support_radius / self.cell_size)))
        while stack:
            bottom, top, node_cell_indices = stack.pop()
            if node_cell_indices.size == 0:
                continue

            node_counts = cell_counts[node_cell_indices]
            n_points = int(np.sum(node_counts, dtype=np.int64))
            width = int(top[0] - bottom[0])
            if width <= ghost_cells or n_points <= self._tree_recursion_cap:
                leaves.append((bottom, top, node_cell_indices))
                continue

            pivot = (bottom + top) // 2
            pivot_plus = pivot + ghost_cells
            pivot_minus = pivot - ghost_cells
            node_coords = cell_coords[node_cell_indices]

            x_lo = node_coords[:, 0] < pivot_plus[0]
            x_hi = node_coords[:, 0] >= pivot_minus[0]
            y_lo = node_coords[:, 1] < pivot_plus[1]
            y_hi = node_coords[:, 1] >= pivot_minus[1]
            z_lo = node_coords[:, 2] < pivot_plus[2]
            z_hi = node_coords[:, 2] >= pivot_minus[2]

            child_masks = (
                x_lo & y_lo & z_lo,
                x_hi & y_lo & z_lo,
                x_lo & y_hi & z_lo,
                x_hi & y_hi & z_lo,
                x_lo & y_lo & z_hi,
                x_hi & y_lo & z_hi,
                x_lo & y_hi & z_hi,
                x_hi & y_hi & z_hi,
            )

            child_domains = (
                (bottom.copy(), pivot.copy()),
                (np.array((pivot[0], bottom[1], bottom[2]), dtype=np.int64), np.array((top[0], pivot[1], pivot[2]), dtype=np.int64)),
                (np.array((bottom[0], pivot[1], bottom[2]), dtype=np.int64), np.array((pivot[0], top[1], pivot[2]), dtype=np.int64)),
                (np.array((pivot[0], pivot[1], bottom[2]), dtype=np.int64), np.array((top[0], top[1], pivot[2]), dtype=np.int64)),
                (np.array((bottom[0], bottom[1], pivot[2]), dtype=np.int64), np.array((pivot[0], pivot[1], top[2]), dtype=np.int64)),
                (np.array((pivot[0], bottom[1], pivot[2]), dtype=np.int64), np.array((top[0], pivot[1], top[2]), dtype=np.int64)),
                (np.array((bottom[0], pivot[1], pivot[2]), dtype=np.int64), np.array((pivot[0], top[1], top[2]), dtype=np.int64)),
                (pivot.copy(), top.copy()),
            )

            for child_i in range(7, -1, -1):
                mask = child_masks[child_i]
                if np.any(mask):
                    stack.append((child_domains[child_i][0], child_domains[child_i][1], node_cell_indices[mask]))

        return leaves

    def _gather_tree_points_for_records(
        self,
        sorted_indices: np.ndarray,
        sorted_positions: np.ndarray,
        starts: np.ndarray,
        counts: np.ndarray,
        inside_records: np.ndarray,
        extended_bottom: np.ndarray,
        extended_top: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        point_idx, point_pos = _expand_sorted_runs(sorted_indices, sorted_positions, starts, counts)
        if point_idx.size == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_p = np.empty((0, 3), dtype=sorted_positions.dtype)
            empty_b = np.empty(0, dtype=bool)
            return empty_i, empty_p, empty_b, empty_b

        counts64 = np.asarray(counts, dtype=np.int64)
        inside_point_mask = np.repeat(inside_records, counts64)
        keep_mask = inside_point_mask.copy()
        if np.any(~inside_point_mask):
            outside_box = np.logical_and(
                point_pos[~inside_point_mask] >= extended_bottom[None, :],
                point_pos[~inside_point_mask] <= extended_top[None, :],
            ).all(axis=1)
            keep_mask[~inside_point_mask] = outside_box
        return point_idx, point_pos, inside_point_mask, keep_mask

    def _gather_tree_leaf_points(
        self,
        leaf_bottom: np.ndarray,
        leaf_top: np.ndarray,
        leaf_cell_indices: np.ndarray,
        tree_cell_set: np.ndarray,
        tree_cell_coords: np.ndarray,
        tree_cell_starts: np.ndarray,
        tree_cell_counts: np.ndarray,
        fluid_order: np.ndarray,
        fluid_sorted_positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if leaf_cell_indices.size == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_p = np.empty((0, 3), dtype=np.float32)
            return empty_i, empty_p, empty_i, empty_p, empty_i, empty_p

        cell_set = tree_cell_set[leaf_cell_indices]
        cell_coords = tree_cell_coords[leaf_cell_indices]
        inside_cells = np.logical_and(cell_coords >= leaf_bottom[None, :], cell_coords < leaf_top[None, :]).all(axis=1)

        leaf_float_bottom = self._tree_grid_origin + leaf_bottom.astype(np.float64) * self.cell_size
        leaf_float_top = self._tree_grid_origin + leaf_top.astype(np.float64) * self.cell_size
        extended_bottom = (leaf_float_bottom - self.config.support_radius).astype(np.float32, copy=False)
        extended_top = (leaf_float_top + self.config.support_radius).astype(np.float32, copy=False)

        fluid_record_mask = cell_set == 0
        fluid_record_indices = leaf_cell_indices[fluid_record_mask]
        fluid_inside_records = inside_cells[fluid_record_mask]
        fluid_starts = tree_cell_starts[fluid_record_indices]
        fluid_counts = tree_cell_counts[fluid_record_indices]
        fluid_idx, fluid_pos, fluid_inside_mask, fluid_keep_mask = self._gather_tree_points_for_records(
            fluid_order,
            fluid_sorted_positions,
            fluid_starts,
            fluid_counts,
            fluid_inside_records,
            extended_bottom,
            extended_top,
        )
        candidate_fluid_idx = fluid_idx[fluid_keep_mask]
        candidate_fluid_pos = fluid_pos[fluid_keep_mask]
        kept_fluid_inside = fluid_inside_mask[fluid_keep_mask]
        owner_idx = candidate_fluid_idx[kept_fluid_inside]
        owner_pos = candidate_fluid_pos[kept_fluid_inside]

        boundary_record_mask = cell_set == 1
        boundary_record_indices = leaf_cell_indices[boundary_record_mask]
        boundary_inside_records = inside_cells[boundary_record_mask]
        boundary_starts = tree_cell_starts[boundary_record_indices]
        boundary_counts = tree_cell_counts[boundary_record_indices]
        boundary_idx, boundary_pos, _, boundary_keep_mask = self._gather_tree_points_for_records(
            self._tree_boundary_order,
            self._tree_boundary_sorted_positions32,
            boundary_starts,
            boundary_counts,
            boundary_inside_records,
            extended_bottom,
            extended_top,
        )
        candidate_boundary_idx = boundary_idx[boundary_keep_mask]
        candidate_boundary_pos = boundary_pos[boundary_keep_mask]

        return owner_idx, owner_pos, candidate_fluid_idx, candidate_fluid_pos, candidate_boundary_idx, candidate_boundary_pos

    def _find_neighbors_tree(self) -> None:
        if self._steps_per_z_sort > 0 and (self._neighbor_search_counter % self._steps_per_z_sort == 0):
            self._perform_z_sort()
        self._neighbor_search_counter += 1

        radius2 = self.config.support_radius * self.config.support_radius
        fluid_cell_ids = self._compute_tree_cell_ids(self.positions)
        (
            fluid_order,
            fluid_cells,
            fluid_starts,
            fluid_counts,
            _,
        ) = _build_compact_cell_index(fluid_cell_ids, self._tree_grid_cell_count)
        fluid_cell_coords = self._tree_cell_ids_to_coords(fluid_cells)
        fluid_sorted_positions = self.positions[fluid_order].astype(np.float32, copy=True)

        tree_cell_set = np.concatenate(
            (
                np.zeros(fluid_cells.size, dtype=np.int8),
                np.ones(self._tree_boundary_cells.size, dtype=np.int8),
            )
        )
        tree_cell_coords = np.vstack((fluid_cell_coords, self._tree_boundary_cell_coords)).astype(np.int64, copy=False)
        tree_cell_starts = np.concatenate((fluid_starts, self._tree_boundary_starts)).astype(np.int64, copy=False)
        tree_cell_counts = np.concatenate((fluid_counts, self._tree_boundary_counts)).astype(np.int64, copy=False)

        leaves = self._build_tree_leaves(tree_cell_coords, tree_cell_counts)

        fluid_owner_chunks: list[np.ndarray] = []
        fluid_neighbor_chunks: list[np.ndarray] = []
        boundary_owner_chunks: list[np.ndarray] = []
        boundary_neighbor_chunks: list[np.ndarray] = []

        for leaf_bottom, leaf_top, leaf_cell_indices in leaves:
            (
                owner_idx,
                owner_pos,
                candidate_fluid_idx,
                candidate_fluid_pos,
                candidate_boundary_idx,
                candidate_boundary_pos,
            ) = self._gather_tree_leaf_points(
                leaf_bottom,
                leaf_top,
                leaf_cell_indices,
                tree_cell_set,
                tree_cell_coords,
                tree_cell_starts,
                tree_cell_counts,
                fluid_order,
                fluid_sorted_positions,
            )

            owner, neighbor = _query_pairs_to_candidates(
                owner_pos,
                owner_idx,
                candidate_fluid_pos,
                candidate_fluid_idx,
                radius2,
                exclude_self=False,
                require_owner_lt=True,
            )
            if owner.size:
                fluid_owner_chunks.append(owner)
                fluid_neighbor_chunks.append(neighbor)

            owner, neighbor = _query_pairs_to_candidates(
                owner_pos,
                owner_idx,
                candidate_boundary_pos,
                candidate_boundary_idx,
                radius2,
                exclude_self=False,
            )
            if owner.size:
                boundary_owner_chunks.append(owner)
                boundary_neighbor_chunks.append(neighbor)

        if fluid_owner_chunks:
            fluid_pairs = np.column_stack(
                (
                    np.concatenate(fluid_owner_chunks).astype(np.int32, copy=False),
                    np.concatenate(fluid_neighbor_chunks).astype(np.int32, copy=False),
                )
            )
        else:
            fluid_pairs = np.empty((0, 2), dtype=np.int32)

        if boundary_owner_chunks:
            boundary_owner = np.concatenate(boundary_owner_chunks).astype(np.int32, copy=False)
            boundary_neighbor = np.concatenate(boundary_neighbor_chunks).astype(np.int32, copy=False)
        else:
            boundary_owner = np.empty(0, dtype=np.int32)
            boundary_neighbor = np.empty(0, dtype=np.int32)

        self._precompute_neighbor_data(fluid_pairs, boundary_owner, boundary_neighbor)

    def _find_neighbors_kdtree(self) -> None:
        search_radius = self.config.support_radius
        fluid_tree = cKDTree(self.positions)
        fluid_pairs = fluid_tree.query_pairs(search_radius, output_type="ndarray")
        boundary_pairs = fluid_tree.sparse_distance_matrix(self.boundary_tree, search_radius, output_type="coo_matrix")
        if boundary_pairs.nnz:
            boundary_owner = boundary_pairs.row.astype(np.int32, copy=False)
            boundary_neighbor = boundary_pairs.col.astype(np.int32, copy=False)
        else:
            boundary_owner = np.empty(0, dtype=np.int32)
            boundary_neighbor = np.empty(0, dtype=np.int32)
        self._precompute_neighbor_data(fluid_pairs, boundary_owner, boundary_neighbor)

    def _find_neighbors(self) -> None:
        pairs = self.search_backend.find_pairs(self)
        self._precompute_neighbor_data(pairs.fluid_pairs, pairs.boundary_owner, pairs.boundary_neighbor)

    def _precompute_neighbor_data(
        self,
        fluid_pairs: np.ndarray,
        boundary_owner: np.ndarray,
        boundary_neighbor: np.ndarray,
    ) -> None:
        h = self.config.support_radius
        h2 = h * h
        cfg = self.config
        count = self.positions.shape[0]
        if fluid_pairs.size:
            fluid_pairs = np.asarray(fluid_pairs, dtype=np.int32)
            fluid_count = fluid_pairs.shape[0]
            self._ensure_fluid_pair_capacity(fluid_count)
            self._fluid_i_buf[:fluid_count] = fluid_pairs[:, 0]
            self._fluid_j_buf[:fluid_count] = fluid_pairs[:, 1]
            self.fluid_i = self._fluid_i_buf[:fluid_count]
            self.fluid_j = self._fluid_j_buf[:fluid_count]
            self.fluid_displacements = self._fluid_displacements_buf[:fluid_count]
            np.subtract(
                self.positions[self.fluid_i],
                self.positions[self.fluid_j],
                out=self.fluid_displacements,
            )
            self.fluid_dist2 = self._fluid_dist2_buf[:fluid_count]
            np.einsum("ij,ij->i", self.fluid_displacements, self.fluid_displacements, out=self.fluid_dist2)
            self.fluid_pair_index, self.fluid_pair_sign, self.fluid_pair_ptr = _build_pair_incidence(
                self.fluid_i,
                self.fluid_j,
                count,
            )
        else:
            self.fluid_i = self._fluid_i_buf[:0]
            self.fluid_j = self._fluid_j_buf[:0]
            self.fluid_displacements = self._fluid_displacements_buf[:0]
            self.fluid_dist2 = self._fluid_dist2_buf[:0]
            self.fluid_pair_index = np.empty(0, dtype=np.int32)
            self.fluid_pair_sign = np.empty(0, dtype=np.float64)
            self.fluid_pair_ptr = np.zeros(count + 1, dtype=np.int64)
        self.total_neighbor_counts.fill(0)
        self.total_neighbor_counts += np.diff(self.fluid_pair_ptr)

        if not self.boundary_model.uses_explicit_neighbors:
            self._precompute_boundary_volume_map(count, h, h2, cfg)
        elif boundary_owner.size:
            boundary_count = boundary_owner.shape[0]
            self._ensure_boundary_pair_capacity(boundary_count)
            self._boundary_owner_buf[:boundary_count] = boundary_owner
            self._boundary_neighbor_buf[:boundary_count] = boundary_neighbor
            self.boundary_owner, self.boundary_neighbor, self.boundary_ptr = _pack_pairs_by_owner(
                self._boundary_owner_buf[:boundary_count],
                self._boundary_neighbor_buf[:boundary_count],
                count,
                self.boundary_positions.shape[0],
            )
            self.boundary_displacements = self._boundary_displacements_buf[:boundary_count]
            np.subtract(
                self.positions[self.boundary_owner],
                self.boundary_positions[self.boundary_neighbor],
                out=self.boundary_displacements,
            )
            self.boundary_pair_velocities = self._boundary_pair_velocity_buf[:boundary_count]
            self.boundary_pair_velocities[:] = self.boundary_model.point_velocities(
                self.boundary_positions[self.boundary_neighbor]
            )
            self.boundary_dist2 = self._boundary_dist2_buf[:boundary_count]
            np.einsum("ij,ij->i", self.boundary_displacements, self.boundary_displacements, out=self.boundary_dist2)
        else:
            self.boundary_owner, self.boundary_neighbor, self.boundary_ptr = _pack_pairs_by_owner(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                count,
                self.boundary_positions.shape[0],
            )
            self.boundary_displacements = self._boundary_displacements_buf[:0]
            self.boundary_pair_velocities = self._boundary_pair_velocity_buf[:0]
            self.boundary_dist2 = self._boundary_dist2_buf[:0]
        boundary_counts = np.diff(self.boundary_ptr)
        self.total_neighbor_counts += boundary_counts

        if self.fluid_i.size:
            norms = np.sqrt(self.fluid_dist2)
            self.fluid_gradients = self._fluid_gradients_buf[:self.fluid_i.size]
            self.fluid_kernel_values = self._fluid_kernel_values_buf[:self.fluid_i.size]
            cubic_kernel_gradient_and_value_array(
                self.fluid_displacements,
                h,
                norms=norms,
                out_gradients=self.fluid_gradients,
                out_values=self.fluid_kernel_values,
            )
            self.fluid_visc_scales = self._fluid_visc_scales_buf[:self.fluid_i.size]
            self.fluid_visc_scales[:] = (10.0 * cfg.viscosity * cfg.particle_mass) / (self.fluid_dist2 + 0.01 * h2)
            self._reduce_fluid_vector_antisymmetric(self.fluid_gradients, self.fluid_grad_sum)
            fluid_grad_sq = self._fluid_pair_scalar_buf[:self.fluid_i.size]
            np.einsum("ij,ij->i", self.fluid_gradients, self.fluid_gradients, out=fluid_grad_sq)
            self._reduce_fluid_scalar_symmetric(fluid_grad_sq, self.fluid_grad_sq_sum)
        else:
            self.fluid_grad_sum.fill(0.0)
            self.fluid_grad_sq_sum.fill(0.0)
            self.fluid_gradients = self._fluid_gradients_buf[:0]
            self.fluid_kernel_values = self._fluid_kernel_values_buf[:0]
            self.fluid_visc_scales = self._fluid_visc_scales_buf[:0]

        if (not self.boundary_model.uses_explicit_neighbors) and self.boundary_owner.size:
            norms = np.sqrt(self.boundary_dist2)
            self.boundary_gradients = self._boundary_gradients_buf[:self.boundary_owner.size]
            self.boundary_kernel_values = self._boundary_kernel_values_buf[:self.boundary_owner.size]
            cubic_kernel_gradient_and_value_array(
                self.boundary_displacements,
                h,
                norms=norms,
                out_gradients=self.boundary_gradients,
                out_values=self.boundary_kernel_values,
            )
            self.boundary_visc_scales = self._boundary_visc_scales_buf[:self.boundary_owner.size]
            self.boundary_visc_scales[:] = (
                10.0 * cfg.boundary_viscosity * cfg.density0 * self.boundary_virtual_volumes / (self.boundary_dist2 + 0.01 * h2)
            )
            weighted_boundary_grads = self.boundary_virtual_volumes[:, None] * self.boundary_gradients
            self.boundary_grad_sum[:] = _segment_sum_vector(weighted_boundary_grads, self.boundary_ptr, count)
            self.boundary_kernel_weighted_sum[:] = _segment_sum_scalar(
                self.boundary_virtual_volumes * self.boundary_kernel_values,
                self.boundary_ptr,
                count,
            )
            boundary_vel_dot_grad = self.boundary_virtual_volumes * np.einsum(
                "ij,ij->i",
                self.boundary_pair_velocities,
                self.boundary_gradients,
            )
            self.boundary_velocity_grad_sum[:] = _segment_sum_scalar(boundary_vel_dot_grad, self.boundary_ptr, count)
        elif self.boundary_owner.size:
            norms = np.sqrt(self.boundary_dist2)
            self.boundary_gradients = self._boundary_gradients_buf[:self.boundary_owner.size]
            self.boundary_kernel_values = self._boundary_kernel_values_buf[:self.boundary_owner.size]
            cubic_kernel_gradient_and_value_array(
                self.boundary_displacements,
                h,
                norms=norms,
                out_gradients=self.boundary_gradients,
                out_values=self.boundary_kernel_values,
            )
            self.boundary_visc_scales = self._boundary_visc_scales_buf[:self.boundary_owner.size]
            self.boundary_visc_scales[:] = (
                10.0
                * cfg.boundary_viscosity
                * cfg.density0
                * self.boundary_volumes[self.boundary_neighbor]
                / (self.boundary_dist2 + 0.01 * h2)
            )
            weighted_boundary_grads = self.boundary_volumes[self.boundary_neighbor, None] * self.boundary_gradients
            self.boundary_grad_sum[:] = _segment_sum_vector(weighted_boundary_grads, self.boundary_ptr, count)
            self.boundary_kernel_weighted_sum[:] = _segment_sum_scalar(
                self.boundary_volumes[self.boundary_neighbor] * self.boundary_kernel_values,
                self.boundary_ptr,
                count,
            )
            boundary_vel_dot_grad = self.boundary_volumes[self.boundary_neighbor] * np.einsum(
                "ij,ij->i",
                self.boundary_pair_velocities,
                self.boundary_gradients,
            )
            self.boundary_velocity_grad_sum[:] = _segment_sum_scalar(boundary_vel_dot_grad, self.boundary_ptr, count)
        else:
            self.boundary_gradients = self._boundary_gradients_buf[:0]
            self.boundary_kernel_values = self._boundary_kernel_values_buf[:0]
            self.boundary_visc_scales = self._boundary_visc_scales_buf[:0]
            self.boundary_grad_sum.fill(0.0)
            self.boundary_kernel_weighted_sum.fill(0.0)
            self.boundary_velocity_grad_sum.fill(0.0)

    def _precompute_boundary_volume_map(
        self,
        count: int,
        h: float,
        h2: float,
        cfg: DamBreakConfig,
    ) -> None:
        boundary_data = self.boundary_model.volume_map_data()
        boundary_count = boundary_data.owner.shape[0]
        self.boundary_virtual_positions = boundary_data.xj
        self.boundary_virtual_volumes = boundary_data.volume

        if boundary_count == 0:
            self.boundary_owner = np.empty(0, dtype=np.int32)
            self.boundary_neighbor = np.empty(0, dtype=np.int32)
            self.boundary_ptr = np.zeros(count + 1, dtype=np.int64)
            self.boundary_displacements = self._boundary_displacements_buf[:0]
            self.boundary_pair_velocities = self._boundary_pair_velocity_buf[:0]
            self.boundary_dist2 = self._boundary_dist2_buf[:0]
            self.boundary_gradients = self._boundary_gradients_buf[:0]
            self.boundary_kernel_values = self._boundary_kernel_values_buf[:0]
            self.boundary_visc_scales = self._boundary_visc_scales_buf[:0]
            self.boundary_grad_sum.fill(0.0)
            self.boundary_kernel_weighted_sum.fill(0.0)
            self.boundary_velocity_grad_sum.fill(0.0)
            return

        self._ensure_boundary_pair_capacity(boundary_count)
        self._boundary_owner_buf[:boundary_count] = boundary_data.owner
        self.boundary_owner = self._boundary_owner_buf[:boundary_count]
        self.boundary_neighbor = np.empty(0, dtype=np.int32)

        counts = np.bincount(self.boundary_owner, minlength=count).astype(np.int64, copy=False)
        self.boundary_ptr = np.empty(count + 1, dtype=np.int64)
        self.boundary_ptr[0] = 0
        self.boundary_ptr[1:] = np.cumsum(counts)

        self.boundary_displacements = self._boundary_displacements_buf[:boundary_count]
        np.subtract(self.positions[self.boundary_owner], boundary_data.xj, out=self.boundary_displacements)
        self.boundary_pair_velocities = self._boundary_pair_velocity_buf[:boundary_count]
        self.boundary_pair_velocities[:] = boundary_data.velocity
        self.boundary_dist2 = self._boundary_dist2_buf[:boundary_count]
        np.einsum("ij,ij->i", self.boundary_displacements, self.boundary_displacements, out=self.boundary_dist2)

        norms = np.sqrt(self.boundary_dist2)
        self.boundary_gradients = self._boundary_gradients_buf[:boundary_count]
        self.boundary_kernel_values = self._boundary_kernel_values_buf[:boundary_count]
        cubic_kernel_gradient_and_value_array(
            self.boundary_displacements,
            h,
            norms=norms,
            out_gradients=self.boundary_gradients,
            out_values=self.boundary_kernel_values,
        )
        self.boundary_visc_scales = self._boundary_visc_scales_buf[:boundary_count]
        self.boundary_visc_scales[:] = (
            10.0 * cfg.boundary_viscosity * cfg.density0 * boundary_data.volume / (self.boundary_dist2 + 0.01 * h2)
        )
        weighted_boundary_grads = boundary_data.volume[:, None] * self.boundary_gradients
        self.boundary_grad_sum.fill(0.0)
        np.add.at(self.boundary_grad_sum, self.boundary_owner, weighted_boundary_grads)
        self.boundary_kernel_weighted_sum.fill(0.0)
        np.add.at(
            self.boundary_kernel_weighted_sum,
            self.boundary_owner,
            boundary_data.volume * self.boundary_kernel_values,
        )
        boundary_vel_dot_grad = boundary_data.volume * np.einsum(
            "ij,ij->i",
            boundary_data.velocity,
            self.boundary_gradients,
        )
        self.boundary_velocity_grad_sum.fill(0.0)
        np.add.at(self.boundary_velocity_grad_sum, self.boundary_owner, boundary_vel_dot_grad)

    def _compute_densities(self) -> np.ndarray:
        density0 = self.config.density0
        h = self.config.support_radius
        fluid_volume = self.config.fluid_volume
        w0 = cubic_kernel_value(0.0, h)
        if self.fluid_i.size:
            fluid_sum = self._reduce_fluid_scalar_symmetric(self.fluid_kernel_values, self._fluid_density_sum)
        else:
            self._fluid_density_sum.fill(0.0)
            fluid_sum = self._fluid_density_sum
        rho = fluid_volume * (w0 + fluid_sum) + self.boundary_kernel_weighted_sum
        densities = density0 * rho
        return densities

    def _compute_factors(self) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        # grad_p_i = sum_{j fluid} V_j * gradW(xi-xj) + sum_{j bnd} V_j * gradW(xi-xj)
        # C++ non-AVX: grad_p_j = -V_j*gradW; grad_p_i -= grad_p_j => grad_p_i += V_j*gradW
        # Both fluid and boundary contributions ADD to grad_p_i.
        grad_p_i = fluid_volume * self.fluid_grad_sum + self.boundary_grad_sum
        # sum_grad_p_k = sum_{j fluid} ||V_j * gradW_ij||^2  +  ||grad_p_i||^2
        sum_grad_p_k = (fluid_volume * fluid_volume) * self.fluid_grad_sq_sum
        sum_grad_p_k += np.einsum("ij,ij->i", grad_p_i, grad_p_i)
        factors = np.zeros_like(sum_grad_p_k)
        valid = sum_grad_p_k > 1.0e-9
        factors[valid] = 1.0 / sum_grad_p_k[valid]
        return factors

    def _compute_density_change(self, velocities: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        change = np.zeros(self.positions.shape[0], dtype=np.float64)
        if self.fluid_i.size:
            vel_diff = velocities[self.fluid_i] - velocities[self.fluid_j]
            contrib = fluid_volume * np.einsum("ij,ij->i", vel_diff, self.fluid_gradients)
            change += self._reduce_fluid_scalar_symmetric(contrib, self._fluid_scalar_work)
        if self.boundary_owner.size:
            change += np.einsum("ij,ij->i", velocities, self.boundary_grad_sum) - self.boundary_velocity_grad_sum
        return change

    def _compute_pressure_accel(self, pressure_rho2: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        accel = np.zeros_like(self.positions)
        if self.fluid_i.size:
            coeff = -fluid_volume * (pressure_rho2[self.fluid_i] + pressure_rho2[self.fluid_j])
            fluid_terms = coeff[:, None] * self.fluid_gradients
            accel += self._reduce_fluid_vector_antisymmetric(fluid_terms, self._fluid_vector_work)
        if self.boundary_owner.size:
            accel -= pressure_rho2[:, None] * self.boundary_grad_sum
        return accel

    def _compute_aij_pj(self, accel: np.ndarray) -> np.ndarray:
        fluid_volume = self.config.fluid_volume
        result = np.zeros(self.positions.shape[0], dtype=np.float64)
        if self.fluid_i.size:
            accel_diff = accel[self.fluid_i] - accel[self.fluid_j]
            contrib = fluid_volume * np.einsum("ij,ij->i", accel_diff, self.fluid_gradients)
            result += self._reduce_fluid_scalar_symmetric(contrib, self._fluid_scalar_work)
        if self.boundary_owner.size:
            result += np.einsum("ij,ij->i", accel, self.boundary_grad_sum)
        return result

    def _compute_pressure_accel_and_aij_pj(self, pressure_rho2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fluid_volume = self.config.fluid_volume
        count = self.positions.shape[0]
        accel = np.zeros_like(self.positions)

        if self.fluid_i.size:
            fluid_coeff = -fluid_volume * (pressure_rho2[self.fluid_i] + pressure_rho2[self.fluid_j])
            fluid_accel_terms = fluid_coeff[:, None] * self.fluid_gradients
            accel += self._reduce_fluid_vector_antisymmetric(fluid_accel_terms, self._fluid_vector_work)

        if self.boundary_owner.size:
            accel -= pressure_rho2[:, None] * self.boundary_grad_sum

        result = np.zeros(count, dtype=np.float64)
        if self.fluid_i.size:
            accel_diff = accel[self.fluid_i] - accel[self.fluid_j]
            fluid_contrib = fluid_volume * np.einsum("ij,ij->i", accel_diff, self.fluid_gradients)
            result += self._reduce_fluid_scalar_symmetric(fluid_contrib, self._fluid_scalar_work)
        if self.boundary_owner.size:
            result += np.einsum("ij,ij->i", accel, self.boundary_grad_sum)
        return accel, result

    def _divergence_solve(self) -> tuple[int, list[float], float]:
        cfg = self.config
        dt = self.dt
        density_change = np.maximum(self._compute_density_change(self.velocities), 0.0)
        valid = self.total_neighbor_counts >= 20
        density_change = np.where(valid, density_change, 0.0)
        factor = self.factors / dt
        if cfg.enable_divergence_warmstart:
            pressure = np.zeros_like(density_change)
            warmstart_valid = density_change > 0.0
            pressure[warmstart_valid] = 0.5 * np.minimum(self.pressure_rho2_v[warmstart_valid], 0.5) / dt
        else:
            pressure = density_change * factor
        iterations = 0
        eta = (cfg.max_divergence_error_percent * 0.01 * cfg.density0) / dt
        avg_error = np.inf
        history: list[float] = []
        while (iterations < cfg.min_divergence_iterations) or (
            iterations < cfg.max_divergence_iterations and avg_error > eta
        ):
            accel, aij = self._compute_pressure_accel_and_aij_pj(pressure)
            aij_pj = dt * aij
            residual = np.minimum(-density_change - aij_pj, 0.0)
            residual = np.where(valid, residual, 0.0)
            pressure = np.maximum(pressure - cfg.jacobi_omega * (-density_change - aij_pj) * factor, 0.0)
            avg_error = float(np.mean(-cfg.density0 * residual))
            history.append(avg_error)
            iterations += 1
        self.pressure_accel = self._compute_pressure_accel(pressure)
        self.velocities += dt * self.pressure_accel
        if cfg.enable_divergence_warmstart:
            self.pressure_rho2_v.fill(0.0)
            self.pressure_rho2_v[valid] = pressure[valid] * dt
        final_divergence = np.maximum(self._compute_density_change(self.velocities), 0.0)
        final_divergence = np.where(valid, final_divergence, 0.0)
        actual_error = float(np.mean(cfg.density0 * final_divergence))
        return iterations, history, actual_error

    def _pressure_solve(self) -> tuple[int, list[float], float]:
        cfg = self.config
        dt = self.dt
        density_adv = self.densities / cfg.density0 + dt * self._compute_density_change(self.velocities)
        factor = self.factors / (dt * dt)
        if cfg.enable_pressure_warmstart:
            pressure = np.zeros_like(density_adv)
            warmstart_valid = density_adv > 1.0
            pressure[warmstart_valid] = 0.5 * np.minimum(self.pressure_rho2[warmstart_valid], 0.00025) / (dt * dt)
        else:
            pressure = np.maximum(density_adv - 1.0, 0.0) * factor
        iterations = 0
        eta = cfg.max_density_error_percent * 0.01 * cfg.density0
        avg_error = np.inf
        history: list[float] = []
        while (iterations < cfg.min_pressure_iterations) or (
            iterations < cfg.max_pressure_iterations and avg_error > eta
        ):
            accel, aij = self._compute_pressure_accel_and_aij_pj(pressure)
            aij_pj = dt * dt * aij
            residual = np.minimum(1.0 - density_adv - aij_pj, 0.0)
            pressure = np.maximum(pressure - cfg.jacobi_omega * (1.0 - density_adv - aij_pj) * factor, 0.0)
            avg_error = float(np.mean(-cfg.density0 * residual))
            history.append(avg_error)
            iterations += 1
        self.pressure_accel = self._compute_pressure_accel(pressure)
        self.velocities += dt * self.pressure_accel
        if cfg.enable_pressure_warmstart:
            self.pressure_rho2.fill(0.0)
            compressed = density_adv > 1.0
            self.pressure_rho2[compressed] = pressure[compressed] * (dt * dt)
        final_density_adv = self.densities / cfg.density0 + dt * self._compute_density_change(self.velocities)
        actual_error = float(np.mean(np.maximum(final_density_adv - 1.0, 0.0) * cfg.density0))
        return iterations, history, actual_error

    def _update_time_step_size_cfl(self, accelerations: np.ndarray, dt: float) -> float:
        cfg = self.config
        diameter = cfg.particle_diameter
        predicted = self.velocities + accelerations * dt
        max_vel_sq = float(np.max(np.sum(predicted * predicted, axis=1))) if predicted.size else 0.0
        max_vel_sq = max(max_vel_sq, 1.0e-9)
        h = cfg.cfl_factor * 0.4 * (diameter / np.sqrt(max_vel_sq))
        h = min(h, cfg.cfl_max_time_step_size)
        h = max(h, cfg.cfl_min_time_step_size)
        return float(h)

    def step(self) -> SimulationState:
        cfg = self.config
        t0 = perf_counter()
        dt_used = self.dt
        self.boundary_model.project_particles(self.positions, self.velocities)
        self.boundary_model.update_for_fluid(self.positions, self.velocities)
        self._find_neighbors()
        self.densities = self._compute_densities()
        self.factors = self._compute_factors()
        divergence_iterations, divergence_history, divergence_actual = self._divergence_solve()
        accel = np.repeat(cfg.gravity_vec[None, :], self.positions.shape[0], axis=0)
        accel += self.viscosity_model.apply(self)
        dt_next = self._update_time_step_size_cfl(accel, dt_used)
        self.velocities += dt_used * accel
        self.dt = dt_next
        pressure_iterations, pressure_history, pressure_actual = self._pressure_solve()
        self.positions += dt_used * self.velocities
        vmax = float(np.max(np.linalg.norm(self.velocities, axis=1)))
        divergence_eta = (cfg.max_divergence_error_percent * 0.01 * cfg.density0) / dt_used
        divergence_actual_density_delta = divergence_actual * dt_used
        pressure_eta = cfg.max_density_error_percent * 0.01 * cfg.density0
        self.last_step_stats = {
            "pressure_iterations": float(pressure_iterations),
            "divergence_iterations": float(divergence_iterations),
            "max_velocity": vmax,
            "elapsed_s": perf_counter() - t0,
            "dt_used": dt_used,
            "dt_next": dt_next,
            "pressure_residual_final": float(pressure_history[-1] if pressure_history else 0.0),
            "pressure_actual_error": pressure_actual,
            "pressure_actual_percent": 100.0 * pressure_actual / cfg.density0,
            "pressure_eta": pressure_eta,
            "divergence_residual_final": float(divergence_history[-1] if divergence_history else 0.0),
            "divergence_actual_error": divergence_actual,
            "divergence_actual_density_delta": divergence_actual_density_delta,
            "divergence_actual_percent": 100.0 * divergence_actual_density_delta / cfg.density0,
            "divergence_eta": divergence_eta,
        }
        self.last_step_diagnostics = {
            "pressure_history": pressure_history,
            "divergence_history": divergence_history,
            "pressure_actual_error": pressure_actual,
            "divergence_actual_error": divergence_actual,
        }
        return SimulationState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            densities=self.densities.copy(),
            time=dt_used,
            step=1,
        )

    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        states: list[SimulationState] = []
        sim_time = 0.0
        for step in range(1, steps + 1):
            state = self.step()
            sim_time += self.last_step_stats.get("dt_used", self.config.dt)
            state.time = sim_time
            state.step = step
            if log_every > 0 and (step % log_every == 0):
                print(
                    f"step={step}/{steps} "
                    f"time={sim_time:.4f} "
                    f"dt={self.last_step_stats.get('dt_used', 0.0):.6f} "
                    f"step_s={self.last_step_stats.get('elapsed_s', 0.0):.3f} "
                    f"vmax={self.last_step_stats.get('max_velocity', 0.0):.4f} "
                    f"p_iter={self.last_step_stats.get('pressure_iterations', 0.0):.0f} "
                    f"d_iter={self.last_step_stats.get('divergence_iterations', 0.0):.0f} "
                    f"p_pct={self.last_step_stats.get('pressure_actual_percent', 0.0):.4f}% "
                    f"div_pct={self.last_step_stats.get('divergence_actual_percent', 0.0):.4f}%",
                    flush=True,
                )
            if save_every and step % save_every == 0:
                states.append(state)
        return states
