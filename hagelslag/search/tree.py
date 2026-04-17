from __future__ import annotations

import numpy as np

from .base import GridNeighborSearchBackend, NeighborPairs
from .common import build_compact_cell_index, expand_sorted_runs, query_pairs_to_candidates


def build_tree_leaves(search: GridNeighborSearchBackend, cell_coords: np.ndarray, cell_counts: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    leaves: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if cell_coords.shape[0] == 0:
        return leaves
    root_bottom = np.zeros(3, dtype=np.int64)
    root_top = search.grid.tree_grid_dims64.copy()
    stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(root_bottom, root_top, np.arange(cell_coords.shape[0], dtype=np.int32))]
    ghost_cells = search.grid.neighbor_cell_radius
    while stack:
        bottom, top, node_cell_indices = stack.pop()
        if node_cell_indices.size == 0:
            continue
        node_counts = cell_counts[node_cell_indices]
        n_points = int(np.sum(node_counts, dtype=np.int64))
        width = int(top[0] - bottom[0])
        if width <= ghost_cells or n_points <= search.grid.tree_recursion_cap:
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


def gather_tree_points_for_records(
    sorted_indices: np.ndarray,
    sorted_positions: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    inside_records: np.ndarray,
    extended_bottom: np.ndarray,
    extended_top: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    point_idx, point_pos = expand_sorted_runs(sorted_indices, sorted_positions, starts, counts)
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


def gather_tree_leaf_points(
    search: GridNeighborSearchBackend,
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
    leaf_float_bottom = search.grid.tree_grid_origin + leaf_bottom.astype(np.float64) * search.grid.cell_size
    leaf_float_top = search.grid.tree_grid_origin + leaf_top.astype(np.float64) * search.grid.cell_size
    extended_bottom = (leaf_float_bottom - search.config.support_radius).astype(np.float32, copy=False)
    extended_top = (leaf_float_top + search.config.support_radius).astype(np.float32, copy=False)

    fluid_record_mask = cell_set == 0
    fluid_record_indices = leaf_cell_indices[fluid_record_mask]
    fluid_inside_records = inside_cells[fluid_record_mask]
    fluid_starts = tree_cell_starts[fluid_record_indices]
    fluid_counts = tree_cell_counts[fluid_record_indices]
    fluid_idx, fluid_pos, fluid_inside_mask, fluid_keep_mask = gather_tree_points_for_records(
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
    boundary_idx, boundary_pos, _, boundary_keep_mask = gather_tree_points_for_records(
        search.boundary_order,
        search.boundary_sorted_positions32,
        boundary_starts,
        boundary_counts,
        boundary_inside_records,
        extended_bottom,
        extended_top,
    )
    candidate_boundary_idx = boundary_idx[boundary_keep_mask]
    candidate_boundary_pos = boundary_pos[boundary_keep_mask]
    return owner_idx, owner_pos, candidate_fluid_idx, candidate_fluid_pos, candidate_boundary_idx, candidate_boundary_pos


class TreeNeighborSearch(GridNeighborSearchBackend):
    def setup(self, solver: object) -> None:
        (
            self.boundary_order,
            self.boundary_cells,
            self.boundary_starts,
            self.boundary_counts,
            _,
        ) = build_compact_cell_index(self.grid.compute_cell_ids(solver.boundary_positions, tree=True), self.grid.tree_grid_cell_count)
        self.boundary_cell_coords = self.grid.cell_ids_to_coords(self.boundary_cells, tree=True)
        self.boundary_sorted_positions32 = solver.boundary_positions[self.boundary_order].astype(np.float32, copy=True)

    def find_pairs(self, solver: object) -> NeighborPairs:
        self.grid.maybe_z_sort(solver, tree=True)
        radius2 = solver.config.support_radius * solver.config.support_radius
        fluid_cell_ids = self.grid.compute_cell_ids(solver.positions, tree=True)
        fluid_order, fluid_cells, fluid_starts, fluid_counts, _ = build_compact_cell_index(fluid_cell_ids, self.grid.tree_grid_cell_count)
        fluid_cell_coords = self.grid.cell_ids_to_coords(fluid_cells, tree=True)
        fluid_sorted_positions = solver.positions[fluid_order].astype(np.float32, copy=True)
        tree_cell_set = np.concatenate((np.zeros(fluid_cells.size, dtype=np.int8), np.ones(self.boundary_cells.size, dtype=np.int8)))
        tree_cell_coords = np.vstack((fluid_cell_coords, self.boundary_cell_coords)).astype(np.int64, copy=False)
        tree_cell_starts = np.concatenate((fluid_starts, self.boundary_starts)).astype(np.int64, copy=False)
        tree_cell_counts = np.concatenate((fluid_counts, self.boundary_counts)).astype(np.int64, copy=False)
        leaves = build_tree_leaves(self, tree_cell_coords, tree_cell_counts)
        fluid_owner_chunks: list[np.ndarray] = []
        fluid_neighbor_chunks: list[np.ndarray] = []
        boundary_owner_chunks: list[np.ndarray] = []
        boundary_neighbor_chunks: list[np.ndarray] = []
        for leaf_bottom, leaf_top, leaf_cell_indices in leaves:
            owner_idx, owner_pos, candidate_fluid_idx, candidate_fluid_pos, candidate_boundary_idx, candidate_boundary_pos = gather_tree_leaf_points(
                self,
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
            owner, neighbor = query_pairs_to_candidates(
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
            owner, neighbor = query_pairs_to_candidates(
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
        fluid_pairs = np.column_stack((np.concatenate(fluid_owner_chunks).astype(np.int32, copy=False), np.concatenate(fluid_neighbor_chunks).astype(np.int32, copy=False))) if fluid_owner_chunks else np.empty((0, 2), dtype=np.int32)
        boundary_owner = np.concatenate(boundary_owner_chunks).astype(np.int32, copy=False) if boundary_owner_chunks else np.empty(0, dtype=np.int32)
        boundary_neighbor = np.concatenate(boundary_neighbor_chunks).astype(np.int32, copy=False) if boundary_neighbor_chunks else np.empty(0, dtype=np.int32)
        return NeighborPairs(fluid_pairs=fluid_pairs, boundary_owner=boundary_owner, boundary_neighbor=boundary_neighbor)
