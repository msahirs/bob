from __future__ import annotations

from ..runtime.config import DamBreakConfig
from .compact_nsearch import CompactNSearch


NeighborSearchBackend = CompactNSearch


def create_neighbor_search(config: DamBreakConfig) -> NeighborSearchBackend:
    return CompactNSearch.from_config(config)
