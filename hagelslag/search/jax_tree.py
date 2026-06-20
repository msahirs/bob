from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .jax_utils import (
    JaxSearchGrid,
    ceil_positive,
    estimate_particle_count,
    lattice_cell_capacity,
    make_grid,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class TreeNSearch:
    """TreeNSearch-style backend. Now provides the uniform grid (cell size, z-sort) that
    the solver and boundaries share; the fluid pair query itself is done by CompactNSearch."""

    grid: JaxSearchGrid
    support_radius: float
    max_cells_per_leaf: int
    max_particles_per_leaf: int
    max_octree_nodes: int
    tree_recursion_cap: int
    ghost_cell_count: int

    def tree_flatten(self) -> tuple[tuple[JaxSearchGrid], tuple[float, int, int, int, int, int]]:
        return (
            (self.grid,),
            (
                self.support_radius,
                self.max_cells_per_leaf,
                self.max_particles_per_leaf,
                self.max_octree_nodes,
                self.tree_recursion_cap,
                self.ghost_cell_count,
            ),
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[float, int, int, int, int, int],
        children: tuple[JaxSearchGrid],
    ) -> "TreeNSearch":
        (
            support_radius,
            max_cells_per_leaf,
            max_particles_per_leaf,
            max_octree_nodes,
            tree_recursion_cap,
            ghost_cell_count,
        ) = aux_data
        return cls(
            grid=children[0],
            support_radius=support_radius,
            max_cells_per_leaf=max_cells_per_leaf,
            max_particles_per_leaf=max_particles_per_leaf,
            max_octree_nodes=max_octree_nodes,
            tree_recursion_cap=tree_recursion_cap,
            ghost_cell_count=ghost_cell_count,
        )

    @classmethod
    def from_config(cls, config: DamBreakConfig) -> "TreeNSearch":
        support_radius = float(config.support_radius)
        cell_size_factor = 1.5 if config.neighbor_cell_size_factor is None else float(config.neighbor_cell_size_factor)
        cell_size = support_radius * cell_size_factor
        cell_radius = max(ceil_positive(support_radius / cell_size), 1)
        estimated_particle_count = estimate_particle_count(config)
        max_particles_per_cell = lattice_cell_capacity(
            cell_size,
            config.spacing_vec,
            config.neighbor_max_particles_per_cell,
            inclusive_endpoint_padding=True,
        )
        max_cells_per_leaf = max(int(config.tree_nsearch_recursion_cap), 1)
        max_particles_per_leaf = max_cells_per_leaf * max_particles_per_cell
        max_octree_nodes = max(16, 8 * ceil_positive(estimated_particle_count / max(max_particles_per_leaf, 1)))
        return cls(
            grid=make_grid(
                config,
                cell_size=cell_size,
                max_particles_per_cell=max_particles_per_cell,
                cell_radius=cell_radius,
            ),
            support_radius=support_radius,
            max_cells_per_leaf=max_cells_per_leaf,
            max_particles_per_leaf=max_particles_per_leaf,
            max_octree_nodes=max_octree_nodes,
            tree_recursion_cap=int(config.tree_nsearch_recursion_cap),
            ghost_cell_count=max(2 * cell_radius + 1, 1),
        )
