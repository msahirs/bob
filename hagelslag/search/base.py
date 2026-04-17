from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..runtime.config import DamBreakConfig
from .common import build_neighbor_offsets, build_tree_grid, morton3_codes, normalize_backend_name


@dataclass(slots=True)
class NeighborPairs:
    fluid_pairs: np.ndarray
    boundary_owner: np.ndarray
    boundary_neighbor: np.ndarray


def _default_cell_size_factor(backend_name: str) -> float:
    if backend_name == "compactnsearch":
        return 2.0
    if backend_name == "treensearch":
        return 1.5
    return 1.0


@dataclass(slots=True)
class SearchGrid:
    grid_origin: np.ndarray
    cell_size: float
    neighbor_cell_radius: int
    grid_dims: np.ndarray
    grid_strides: np.ndarray
    full_neighbor_offsets: np.ndarray
    full_neighbor_cell_offsets: np.ndarray
    fluid_neighbor_offsets: np.ndarray
    fluid_neighbor_cell_offsets: np.ndarray
    grid_cell_count: int
    grid_dims64: np.ndarray
    tree_grid_origin: np.ndarray
    tree_grid_dims: np.ndarray
    tree_grid_strides: np.ndarray
    tree_grid_dims64: np.ndarray
    tree_grid_cell_count: int
    tree_recursion_cap: int
    steps_per_z_sort: int
    neighbor_search_counter: int = 0

    @classmethod
    def from_config(cls, config: DamBreakConfig, backend_name: str) -> SearchGrid:
        grid_origin = np.asarray(config.domain_min, dtype=np.float64)
        span = np.asarray(config.domain_max, dtype=np.float64) - grid_origin
        if config.neighbor_cell_size_factor is None:
            cell_size_factor = _default_cell_size_factor(backend_name)
        else:
            cell_size_factor = float(config.neighbor_cell_size_factor)
        cell_size = float(config.support_radius * cell_size_factor)
        neighbor_cell_radius = max(1, int(np.ceil(config.support_radius / cell_size)))
        grid_dims = np.maximum(np.ceil(span / cell_size).astype(np.int32) + 1, 1)
        grid_strides = np.array(
            [
                1,
                int(grid_dims[0]),
                int(grid_dims[0]) * int(grid_dims[1]),
            ],
            dtype=np.int64,
        )
        (
            full_neighbor_offsets,
            full_neighbor_cell_offsets,
            fluid_neighbor_offsets,
            fluid_neighbor_cell_offsets,
        ) = build_neighbor_offsets(neighbor_cell_radius, grid_strides)
        tree_grid_origin, _, tree_grid_dims = build_tree_grid(
            np.asarray(config.domain_min, dtype=np.float64),
            np.asarray(config.domain_max, dtype=np.float64),
            cell_size,
        )
        tree_grid_strides = np.array(
            [
                1,
                int(tree_grid_dims[0]),
                int(tree_grid_dims[0]) * int(tree_grid_dims[1]),
            ],
            dtype=np.int64,
        )
        return cls(
            grid_origin=grid_origin,
            cell_size=cell_size,
            neighbor_cell_radius=neighbor_cell_radius,
            grid_dims=grid_dims,
            grid_strides=grid_strides,
            full_neighbor_offsets=full_neighbor_offsets,
            full_neighbor_cell_offsets=full_neighbor_cell_offsets,
            fluid_neighbor_offsets=fluid_neighbor_offsets,
            fluid_neighbor_cell_offsets=fluid_neighbor_cell_offsets,
            grid_cell_count=int(np.prod(grid_dims, dtype=np.int64)),
            grid_dims64=grid_dims.astype(np.int64),
            tree_grid_origin=tree_grid_origin,
            tree_grid_dims=tree_grid_dims,
            tree_grid_strides=tree_grid_strides,
            tree_grid_dims64=tree_grid_dims.astype(np.int64),
            tree_grid_cell_count=int(np.prod(tree_grid_dims, dtype=np.int64)),
            tree_recursion_cap=int(config.tree_nsearch_recursion_cap),
            steps_per_z_sort=int(config.steps_per_z_sort),
        )

    def compute_cell_coords(self, positions: np.ndarray, *, tree: bool = False) -> np.ndarray:
        if tree:
            coords = np.floor((positions - self.tree_grid_origin) / self.cell_size).astype(np.int32, copy=False)
            return np.clip(coords, 0, self.tree_grid_dims - 1)
        coords = np.floor((positions - self.grid_origin) / self.cell_size).astype(np.int32, copy=False)
        return np.clip(coords, 0, self.grid_dims - 1)

    def compute_cell_ids(self, positions: np.ndarray, *, tree: bool = False) -> np.ndarray:
        coords = self.compute_cell_coords(positions, tree=tree)
        strides = self.tree_grid_strides if tree else self.grid_strides
        return (coords @ strides).astype(np.int32, copy=False)

    def cell_ids_to_coords(self, cell_ids: np.ndarray, *, tree: bool = False) -> np.ndarray:
        cell_ids64 = np.asarray(cell_ids, dtype=np.int64)
        dims = self.tree_grid_dims if tree else self.grid_dims
        nx = int(dims[0])
        nxy = int(dims[0]) * int(dims[1])
        cz = cell_ids64 // nxy
        rem = cell_ids64 - cz * nxy
        cy = rem // nx
        cx = rem - cy * nx
        return np.column_stack((cx, cy, cz)).astype(np.int64, copy=False)

    def lookup_neighbor_cells(
        self,
        cell_ids: np.ndarray,
        neighbor_offsets: np.ndarray,
        neighbor_cell_offsets: np.ndarray,
        lookup: np.ndarray,
    ) -> np.ndarray:
        if cell_ids.size == 0:
            return np.empty((0, neighbor_cell_offsets.size), dtype=np.int32)

        coords = self.cell_ids_to_coords(cell_ids)
        candidate_coords = coords[:, None, :] + neighbor_offsets[None, :, :]
        valid = np.logical_and(candidate_coords >= 0, candidate_coords < self.grid_dims64[None, None, :]).all(axis=2)
        result = np.full(valid.shape, -1, dtype=np.int32)
        if not np.any(valid):
            return result

        candidate_cell_ids = cell_ids.astype(np.int64, copy=False)[:, None] + neighbor_cell_offsets[None, :]
        result[valid] = lookup[candidate_cell_ids[valid]]
        return result

    def maybe_z_sort(self, time_step: object, *, tree: bool = False) -> None:
        if self.steps_per_z_sort > 0 and (self.neighbor_search_counter % self.steps_per_z_sort == 0) and time_step.positions.shape[0]:
            coords = self.compute_cell_coords(time_step.positions, tree=tree)
            codes = morton3_codes(coords)
            order = np.argsort(codes, kind="stable")
            time_step.reorder_particles(order)
        self.neighbor_search_counter += 1


class NeighborSearchBackend(ABC):
    def __init__(self, config: DamBreakConfig, backend_name: str) -> None:
        self.config = config
        self.backend_name = normalize_backend_name(backend_name)

    def setup(self, solver: object) -> None:
        return None

    @abstractmethod
    def find_pairs(self, solver: object) -> NeighborPairs:
        raise NotImplementedError


class GridNeighborSearchBackend(NeighborSearchBackend):
    def __init__(self, config: DamBreakConfig, backend_name: str) -> None:
        super().__init__(config, backend_name)
        self.grid = SearchGrid.from_config(config, self.backend_name)


def create_search_backend(config: DamBreakConfig) -> NeighborSearchBackend:
    backend = normalize_backend_name(config.neighbor_search_backend)
    if backend == "kdtree":
        from .kdtree import KDTreeNeighborSearch

        return KDTreeNeighborSearch(config, backend)
    if backend == "grid":
        from .grid import UniformGridNeighborSearch

        return UniformGridNeighborSearch(config, backend)
    if backend == "compactnsearch":
        from .compact import CompactGridNeighborSearch

        return CompactGridNeighborSearch(config, backend)
    if backend == "treensearch":
        from .tree import TreeNeighborSearch

        return TreeNeighborSearch(config, backend)
    raise ValueError(f"Unsupported neighbor_search_backend: {config.neighbor_search_backend}")
