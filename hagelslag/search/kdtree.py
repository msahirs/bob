from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .base import NeighborPairs, NeighborSearchBackend


class KDTreeNeighborSearch(NeighborSearchBackend):
    def setup(self, solver: object) -> None:
        if solver.boundary_model.uses_explicit_neighbors and solver.boundary_positions.shape[0]:
            solver.boundary_tree = cKDTree(solver.boundary_positions)
        else:
            solver.boundary_tree = None

    def find_pairs(self, solver: object) -> NeighborPairs:
        search_radius = solver.config.support_radius
        fluid_tree = cKDTree(solver.positions)
        fluid_pairs = fluid_tree.query_pairs(search_radius, output_type="ndarray")
        if not solver.boundary_model.uses_explicit_neighbors or solver.boundary_tree is None:
            return NeighborPairs(
                fluid_pairs=fluid_pairs,
                boundary_owner=np.empty(0, dtype=np.int32),
                boundary_neighbor=np.empty(0, dtype=np.int32),
            )
        boundary_pairs = fluid_tree.sparse_distance_matrix(solver.boundary_tree, search_radius, output_type="coo_matrix")
        if boundary_pairs.nnz:
            boundary_owner = boundary_pairs.row.astype(np.int32, copy=False)
            boundary_neighbor = boundary_pairs.col.astype(np.int32, copy=False)
        else:
            boundary_owner = np.empty(0, dtype=np.int32)
            boundary_neighbor = np.empty(0, dtype=np.int32)
        return NeighborPairs(fluid_pairs=fluid_pairs, boundary_owner=boundary_owner, boundary_neighbor=boundary_neighbor)
