from __future__ import annotations

from ..runtime.config import DamBreakConfig
from .jax_compact import CompactNSearch
from .jax_tree import TreeNSearch

NeighborSearchBackend = CompactNSearch | TreeNSearch


def create_neighbor_search(config: DamBreakConfig) -> NeighborSearchBackend:
    """Build the uniform-grid backend that supplies the shared grid (cell size, z-sort).

    The fluid pair query is done by the host CompactNSearch (search.cns); this backend
    exists for the grid and for the akinci2012 boundary's cell search.
    """
    backend = str(config.neighbor_search_backend).lower()
    if backend == "compactnsearch":
        return CompactNSearch.from_config(config)
    if backend == "treensearch":
        return TreeNSearch.from_config(config)
    raise ValueError(f"Unsupported neighbor_search_backend: {config.neighbor_search_backend}")
