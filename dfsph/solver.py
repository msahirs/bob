from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .geometry import make_boundary_shell, make_fluid_block
from .kernels import (
    cubic_kernel_gradient_and_value_array,
    cubic_kernel_value,
)
from .runtime import DamBreakConfig, SimulationState
from .viscosity import apply_standard_viscosity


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


def _pair_accumulate_scalar_symmetric(
    out: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    out.fill(0.0)
    if values.size:
        np.add.at(out, pair_i, values)
        np.add.at(out, pair_j, values)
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
    disp = pos_a[:, None, :] - pos_b[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", disp, disp)
    if same_set:
        mask = np.triu(dist2 <= radius2, k=1)
    else:
        mask = dist2 <= radius2
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return idx_a[rows], idx_b[cols]


class DFSPHSolver:
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        self.positions = make_fluid_block(config)
        self.velocities = np.zeros_like(self.positions)
        self.densities = np.full(self.positions.shape[0], config.density0, dtype=np.float64)
        self.pressure_accel = np.zeros_like(self.positions)
        self.factors = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.pressure_rho2 = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.pressure_rho2_v = np.zeros(self.positions.shape[0], dtype=np.float64)
        self.boundary_positions = make_boundary_shell(config)
        self.boundary_velocities = np.zeros_like(self.boundary_positions)
        self.boundary_tree = cKDTree(self.boundary_positions)
        self.grid_origin = np.asarray(config.domain_min, dtype=np.float64)
        span = np.asarray(config.domain_max, dtype=np.float64) - self.grid_origin
        self.cell_size = float(config.support_radius)
        self.grid_dims = np.maximum(np.ceil(span / self.cell_size).astype(np.int32) + 1, 1)
        self.grid_strides = np.array(
            [
                1,
                int(self.grid_dims[0]),
                int(self.grid_dims[0]) * int(self.grid_dims[1]),
            ],
            dtype=np.int64,
        )
        self.grid_cell_count = int(np.prod(self.grid_dims, dtype=np.int64))
        self.boundary_volumes = self._compute_boundary_volumes()
        if config.neighbor_search_backend == "grid":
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
        self.boundary_ptr = np.zeros(self.positions.shape[0] + 1, dtype=np.int64)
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
        self._fluid_density_sum = np.zeros(self.positions.shape[0], dtype=np.float64)
        self._fluid_scalar_work = np.zeros(self.positions.shape[0], dtype=np.float64)
        self._fluid_vector_work = np.zeros((self.positions.shape[0], 3), dtype=np.float64)
        self.total_neighbor_counts = np.zeros(self.positions.shape[0], dtype=np.int64)
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}

    def _compute_boundary_volumes(self) -> np.ndarray:
        h = self.config.support_radius
        neighbors = self.boundary_tree.query_ball_point(self.boundary_positions, h, workers=-1, return_sorted=False)
        volumes = np.zeros(self.boundary_positions.shape[0], dtype=np.float64)
        for i, nbs in enumerate(neighbors):
            rho = 0.0
            xi = self.boundary_positions[i]
            for j in nbs:
                rho += cubic_kernel_value(float(np.linalg.norm(xi - self.boundary_positions[j])), h)
            volumes[i] = 1.0 / max(rho, 1.0e-12)
        return volumes

    def _compute_cell_ids(self, positions: np.ndarray) -> np.ndarray:
        coords = np.floor((positions - self.grid_origin) / self.cell_size).astype(np.int32, copy=False)
        coords = np.clip(coords, 0, self.grid_dims - 1)
        return (coords @ self.grid_strides).astype(np.int32, copy=False)

    def _build_static_boundary_grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        boundary_cell_ids = self._compute_cell_ids(self.boundary_positions)
        return _build_cell_index(boundary_cell_ids, self.grid_cell_count)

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
        radius2 = self.config.support_radius * self.config.support_radius
        fluid_cell_ids = self._compute_cell_ids(self.positions)
        fluid_grid_indices, fluid_grid_ptr, fluid_grid_counts, occupied_cells = _build_cell_index(fluid_cell_ids, self.grid_cell_count)

        fluid_pair_owner_chunks: list[np.ndarray] = []
        fluid_pair_neighbor_chunks: list[np.ndarray] = []
        boundary_pair_owner_chunks: list[np.ndarray] = []
        boundary_pair_neighbor_chunks: list[np.ndarray] = []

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

            for dz in (-1, 0, 1):
                nz = cz + dz
                if nz < 0 or nz >= int(self.grid_dims[2]):
                    continue
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= int(self.grid_dims[1]):
                        continue
                    for dx in (-1, 0, 1):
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
        if self.config.neighbor_search_backend == "grid":
            self._find_neighbors_grid()
        else:
            self._find_neighbors_kdtree()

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

        if boundary_owner.size:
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

        if self.boundary_owner.size:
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
        else:
            self.boundary_gradients = self._boundary_gradients_buf[:0]
            self.boundary_kernel_values = self._boundary_kernel_values_buf[:0]
            self.boundary_visc_scales = self._boundary_visc_scales_buf[:0]
            self.boundary_grad_sum.fill(0.0)
            self.boundary_kernel_weighted_sum.fill(0.0)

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
        grad_p_i = fluid_volume * self.fluid_grad_sum - self.boundary_grad_sum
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
            change += np.einsum("ij,ij->i", velocities, self.boundary_grad_sum)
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
        self._find_neighbors()
        self.densities = self._compute_densities()
        self.factors = self._compute_factors()
        divergence_iterations, divergence_history, divergence_actual = self._divergence_solve()
        accel = np.repeat(cfg.gravity_vec[None, :], self.positions.shape[0], axis=0)
        accel += apply_standard_viscosity(
            velocities=self.velocities,
            densities=self.densities,
            particle_mass=cfg.particle_mass,
            viscosity=cfg.viscosity,
            boundary_volumes=self.boundary_volumes,
            boundary_viscosity=cfg.boundary_viscosity,
            density0=cfg.density0,
            fluid_i=self.fluid_i,
            fluid_j=self.fluid_j,
            fluid_displacements=self.fluid_displacements,
            fluid_gradients=self.fluid_gradients,
            fluid_visc_scales=self.fluid_visc_scales,
            boundary_owner=self.boundary_owner,
            boundary_neighbor=self.boundary_neighbor,
            boundary_ptr=self.boundary_ptr,
            boundary_displacements=self.boundary_displacements,
            boundary_gradients=self.boundary_gradients,
            boundary_visc_scales=self.boundary_visc_scales,
        )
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
