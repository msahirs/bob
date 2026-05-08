from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .jax_compact import CompactNSearch
from .jax_tree import TreeNSearch
from .jax_utils import JaxCellTable, JaxPairCandidates, build_cell_table

NeighborSearchBackend = CompactNSearch | TreeNSearch


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class FluidNeighborSearch:
    table: JaxCellTable
    pairs: JaxPairCandidates

    def tree_flatten(self) -> tuple[tuple[JaxCellTable, JaxPairCandidates], None]:
        return (self.table, self.pairs), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[JaxCellTable, JaxPairCandidates]) -> "FluidNeighborSearch":
        del aux_data
        return cls(table=children[0], pairs=children[1])


def create_neighbor_search(config: DamBreakConfig) -> NeighborSearchBackend:
    backend = str(config.neighbor_search_backend).lower()
    if backend == "compactnsearch":
        return CompactNSearch.from_config(config)
    if backend == "treensearch":
        return TreeNSearch.from_config(config)
    raise ValueError(f"Unsupported neighbor_search_backend: {config.neighbor_search_backend}")


@partial(jax.jit, static_argnames=("max_pairs",))
def build_fluid_neighbors(
    search: NeighborSearchBackend,
    positions: jax.Array,
    max_pairs: int,
) -> FluidNeighborSearch:
    table = build_cell_table(search.grid, jnp.asarray(positions), search.grid.max_particles_per_cell)
    pairs = search.build_pair_neighbors(
        jnp.asarray(positions),
        table,
        table.cell_ids,
        max_pairs,
    )
    return FluidNeighborSearch(table=table, pairs=pairs)
