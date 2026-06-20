from __future__ import annotations

from dataclasses import dataclass

import jax

from ..runtime.config import DamBreakConfig
from .jax_utils import JaxSearchGrid, lattice_cell_capacity, make_grid


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class CompactNSearch:
    """CompactNSearch cell-size semantics. Provides the uniform grid (cell size = support
    radius, z-sort) shared by the solver and boundaries; the fluid pair query itself is
    performed by the host CompactNSearch (search.cns)."""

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
            config.neighbor_max_particles_per_cell,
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
