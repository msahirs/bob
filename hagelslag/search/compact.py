from __future__ import annotations

import numpy as np

from .base import GridNeighborSearchBackend, NeighborPairs
from .common import build_compact_cell_index, cell_pair_indices


class CompactGridNeighborSearch(GridNeighborSearchBackend):
    def setup(self, solver: object) -> None:
        (
            self.boundary_order,
            self.boundary_cells,
            self.boundary_starts,
            self.boundary_counts,
            self.boundary_lookup,
        ) = build_compact_cell_index(self.grid.compute_cell_ids(solver.boundary_positions), self.grid.grid_cell_count)

    def find_pairs(self, solver: object) -> NeighborPairs:
        self.grid.maybe_z_sort(solver)

        radius2 = solver.config.support_radius * solver.config.support_radius
        fluid_cell_ids = self.grid.compute_cell_ids(solver.positions)
        fluid_order, fluid_cells, fluid_starts, fluid_counts, fluid_lookup = build_compact_cell_index(
            fluid_cell_ids,
            self.grid.grid_cell_count,
        )
        fluid_neighbor_lookup = self.grid.lookup_neighbor_cells(
            fluid_cells,
            self.grid.fluid_neighbor_offsets,
            self.grid.fluid_neighbor_cell_offsets,
            fluid_lookup,
        )
        boundary_neighbor_lookup = self.grid.lookup_neighbor_cells(
            fluid_cells,
            self.grid.full_neighbor_offsets,
            self.grid.full_neighbor_cell_offsets,
            self.boundary_lookup,
        )

        fluid_pair_owner_chunks: list[np.ndarray] = []
        fluid_pair_neighbor_chunks: list[np.ndarray] = []
        boundary_pair_owner_chunks: list[np.ndarray] = []
        boundary_pair_neighbor_chunks: list[np.ndarray] = []

        for idx in range(fluid_cells.size):
            cell_start = int(fluid_starts[idx])
            cell_end = cell_start + int(fluid_counts[idx])
            fluid_idx_a = fluid_order[cell_start:cell_end]
            pos_a = solver.positions[fluid_idx_a]

            fluid_neighbors = fluid_neighbor_lookup[idx]
            for neighbor_idx in fluid_neighbors[fluid_neighbors >= 0]:
                neigh_start = int(fluid_starts[neighbor_idx])
                neigh_end = neigh_start + int(fluid_counts[neighbor_idx])
                fluid_idx_b = fluid_order[neigh_start:neigh_end]
                same_cell = neighbor_idx == idx
                owner, neighbor = cell_pair_indices(
                    pos_a,
                    fluid_idx_a,
                    solver.positions[fluid_idx_b],
                    fluid_idx_b,
                    radius2,
                    same_set=same_cell,
                )
                if owner.size:
                    fluid_pair_owner_chunks.append(owner)
                    fluid_pair_neighbor_chunks.append(neighbor)

            boundary_neighbors = boundary_neighbor_lookup[idx]
            for neighbor_idx in boundary_neighbors[boundary_neighbors >= 0]:
                neigh_start = int(self.boundary_starts[neighbor_idx])
                neigh_end = neigh_start + int(self.boundary_counts[neighbor_idx])
                boundary_idx = self.boundary_order[neigh_start:neigh_end]
                owner, neighbor = cell_pair_indices(
                    pos_a,
                    fluid_idx_a,
                    solver.boundary_positions[boundary_idx],
                    boundary_idx,
                    radius2,
                    same_set=False,
                )
                if owner.size:
                    boundary_pair_owner_chunks.append(owner)
                    boundary_pair_neighbor_chunks.append(neighbor)

        fluid_pairs = np.column_stack((np.concatenate(fluid_pair_owner_chunks), np.concatenate(fluid_pair_neighbor_chunks))).astype(np.int32, copy=False) if fluid_pair_owner_chunks else np.empty((0, 2), dtype=np.int32)
        boundary_owner = np.concatenate(boundary_pair_owner_chunks).astype(np.int32, copy=False) if boundary_pair_owner_chunks else np.empty(0, dtype=np.int32)
        boundary_neighbor = np.concatenate(boundary_pair_neighbor_chunks).astype(np.int32, copy=False) if boundary_pair_neighbor_chunks else np.empty(0, dtype=np.int32)
        return NeighborPairs(fluid_pairs=fluid_pairs, boundary_owner=boundary_owner, boundary_neighbor=boundary_neighbor)
