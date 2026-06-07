from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .jax_compact import CompactNSearch
from .jax_tree import TreeNSearch
from .jax_utils import JaxCellTable, JaxFluidPairCandidates, build_cell_table

NeighborSearchBackend = CompactNSearch | TreeNSearch


def create_neighbor_search(config: DamBreakConfig) -> NeighborSearchBackend:
    backend = str(config.neighbor_search_backend).lower()
    if backend == "compactnsearch":
        return CompactNSearch.from_config(config)
    if backend == "treensearch":
        return TreeNSearch.from_config(config)
    raise ValueError(f"Unsupported neighbor_search_backend: {config.neighbor_search_backend}")


@partial(jax.jit, static_argnames=("max_pairs", "active_count"))
def build_fluid_neighbors(
    search: NeighborSearchBackend,
    positions: jax.Array,
    max_pairs: int,
    active_count: int | None = None,
) -> tuple[jax.Array, JaxFluidPairCandidates]:
    table = build_cell_table(
        search.grid,
        jnp.asarray(positions),
        search.grid.max_particles_per_cell,
        active_count,
    )
    pairs = search.build_pair_neighbors(
        jnp.asarray(positions),
        table,
        table.cell_ids,
        max_pairs,
        active_count,
    )
    return table.cell_ids, pairs
