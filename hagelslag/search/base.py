from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class NeighborPairs:
    fluid_pairs: np.ndarray
    boundary_owner: np.ndarray
    boundary_neighbor: np.ndarray


class NeighborSearchBackend(ABC):
    def setup(self, solver: object) -> None:
        return None

    @abstractmethod
    def find_pairs(self, solver: object) -> NeighborPairs:
        raise NotImplementedError


def create_search_backend(name: str) -> NeighborSearchBackend:
    backend = str(name).lower()
    if backend == "kdtree":
        from .kdtree import KDTreeNeighborSearch

        return KDTreeNeighborSearch()
    if backend == "grid":
        from .grid import UniformGridNeighborSearch

        return UniformGridNeighborSearch()
    if backend == "compactnsearch":
        from .compact import CompactGridNeighborSearch

        return CompactGridNeighborSearch()
    if backend == "treensearch":
        from .tree import TreeNeighborSearch

        return TreeNeighborSearch()
    raise ValueError(f"Unsupported neighbor_search_backend: {name}")
