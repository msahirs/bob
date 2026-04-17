from __future__ import annotations

import numpy as np

from .base import GridNeighborSearchBackend, NeighborPairs
from .common import build_cell_index, cell_pair_indices


class UniformGridNeighborSearch(GridNeighborSearchBackend):
    def setup(self, solver: object) -> None:
        (
            self.boundary_grid_indices,
            self.boundary_grid_ptr,
            self.boundary_grid_counts,
            self.boundary_occupied_cells,
        ) = build_cell_index(self.grid.compute_cell_ids(solver.boundary_positions), self.grid.grid_cell_count)

    def find_pairs(self, solver: object) -> NeighborPairs:
        radius2 = np.float32(solver.config.support_radius * solver.config.support_radius)
        fluid_cell_ids = self.grid.compute_cell_ids(solver.positions)
        fluid_grid_indices, fluid_grid_ptr, fluid_grid_counts, occupied_cells = build_cell_index(fluid_cell_ids, self.grid.grid_cell_count)

        fluid_pair_owner_chunks: list[np.ndarray] = []
        fluid_pair_neighbor_chunks: list[np.ndarray] = []
        boundary_pair_owner_chunks: list[np.ndarray] = []
        boundary_pair_neighbor_chunks: list[np.ndarray] = []

        cell_radius = self.grid.neighbor_cell_radius
        nx = int(self.grid.grid_dims[0])
        nxy = int(self.grid.grid_dims[0]) * int(self.grid.grid_dims[1])

        for cell_id in occupied_cells:
            cell_start = fluid_grid_ptr[cell_id]
            cell_end = fluid_grid_ptr[cell_id + 1]
            fluid_idx_a = fluid_grid_indices[cell_start:cell_end]
            pos_a = solver.positions[fluid_idx_a]
            cell_id_int = int(cell_id)
            cz = cell_id_int // nxy
            rem = cell_id_int - cz * nxy
            cy = rem // nx
            cx = rem - cy * nx

            for dz in range(-cell_radius, cell_radius + 1):
                nz = cz + dz
                if nz < 0 or nz >= int(self.grid.grid_dims[2]):
                    continue
                for dy in range(-cell_radius, cell_radius + 1):
                    ny = cy + dy
                    if ny < 0 or ny >= int(self.grid.grid_dims[1]):
                        continue
                    for dx in range(-cell_radius, cell_radius + 1):
                        nx_cell = cx + dx
                        if nx_cell < 0 or nx_cell >= int(self.grid.grid_dims[0]):
                            continue
                        neighbor_cell_id = cell_id_int + dx + dy * nx + dz * nxy
                        if fluid_grid_counts[neighbor_cell_id] > 0 and neighbor_cell_id >= cell_id_int:
                            neigh_start = fluid_grid_ptr[neighbor_cell_id]
                            neigh_end = fluid_grid_ptr[neighbor_cell_id + 1]
                            fluid_idx_b = fluid_grid_indices[neigh_start:neigh_end]
                            same_cell = neighbor_cell_id == cell_id_int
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
                        if self.boundary_grid_counts[neighbor_cell_id] > 0:
                            neigh_start = self.boundary_grid_ptr[neighbor_cell_id]
                            neigh_end = self.boundary_grid_ptr[neighbor_cell_id + 1]
                            boundary_idx = self.boundary_grid_indices[neigh_start:neigh_end]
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
