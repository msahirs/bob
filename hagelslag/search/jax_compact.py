from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .jax_utils import (
    JaxCellTable,
    JaxPairCandidates,
    JaxSearchGrid,
    build_fluid_pair_neighbors_from_cell_stencil,
    lattice_cell_capacity,
    make_grid,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class CompactNSearch:
    """Fixed-radius compact cell search with CompactNSearch cell-size semantics."""

    grid: JaxSearchGrid
    support_radius: float

    def tree_flatten(self) -> tuple[tuple[JaxSearchGrid], float]:
        return (self.grid,), self.support_radius

    @classmethod
    def tree_unflatten(cls, aux_data: float, children: tuple[JaxSearchGrid]) -> "CompactNSearch":
        return cls(grid=children[0], support_radius=aux_data)

    @classmethod
    def from_config(cls, config: DamBreakConfig) -> "CompactNSearch":
        support_radius = float(config.support_radius)
        max_particles_per_cell = lattice_cell_capacity(
            support_radius,
            config.spacing_vec,
            max(config.neighbor_max_particles_per_cell, 2 * config.neighbor_max_pairs_per_particle),
            inclusive_endpoint_padding=True,
        )
        return cls(
            grid=make_grid(
                config,
                cell_size=support_radius,
                max_particles_per_cell=max_particles_per_cell,
                cell_radius=1,
            ),
            support_radius=support_radius,
        )

    def build_pair_neighbors(
        self,
        positions: jnp.ndarray,
        table: JaxCellTable,
        particle_cell_ids: jnp.ndarray,
        max_pairs: int,
    ) -> JaxPairCandidates:
        return build_fluid_pair_neighbors_from_cell_stencil(
            self.grid,
            positions,
            table,
            particle_cell_ids,
            self.support_radius,
            max_pairs,
            strict_radius=True,
        )
