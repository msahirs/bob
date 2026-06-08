from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from ..runtime.config import DamBreakConfig
from .jax_utils import (
    JaxCellOccupancy,
    JaxCellTable,
    JaxFluidPairCandidates,
    JaxSearchGrid,
    build_fluid_pair_neighbors_from_cell_stencil,
    ceil_positive,
    estimate_particle_count,
    lattice_cell_capacity,
    make_grid,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class JaxOctreeLeaves:
    bottom: jnp.ndarray
    top: jnp.ndarray
    valid: jnp.ndarray
    overflow_count: jnp.ndarray

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (self.bottom, self.top, self.valid, self.overflow_count), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "JaxOctreeLeaves":
        del aux_data
        return cls(bottom=children[0], top=children[1], valid=children[2], overflow_count=children[3])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class TreeNSearch:
    """TreeNSearch-style backend with tree policy kept out of shared utilities."""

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

    def build_pair_neighbors(
        self,
        positions: jnp.ndarray,
        table: JaxCellTable,
        particle_cell_ids: jnp.ndarray,
        max_pairs: int,
        active_count: int | None = None,
    ) -> JaxFluidPairCandidates:
        return build_fluid_pair_neighbors_from_cell_stencil(
            self.grid,
            positions,
            table,
            particle_cell_ids,
            self.support_radius,
            max_pairs,
            active_count,
            strict_radius=False,
        )


@jax.jit
def _count_cells_in_node(search: TreeNSearch, table: JaxCellOccupancy, bottom: jnp.ndarray, top: jnp.ndarray) -> jnp.ndarray:
    ghost = jnp.asarray(search.ghost_cell_count, dtype=jnp.int32)
    in_node = (
        table.active_valid
        & (table.counts > 0)
        & jnp.all(table.active_cell_coords >= bottom[None, :] - ghost, axis=1)
        & jnp.all(table.active_cell_coords < top[None, :] + ghost, axis=1)
    )
    return jnp.sum(in_node.astype(jnp.int32))


@jax.jit
def _octree_children(bottom: jnp.ndarray, top: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    pivot = (bottom + top) // 2
    low = jnp.stack(
        (
            bottom,
            jnp.array((pivot[0], bottom[1], bottom[2]), dtype=jnp.int32),
            jnp.array((bottom[0], pivot[1], bottom[2]), dtype=jnp.int32),
            jnp.array((pivot[0], pivot[1], bottom[2]), dtype=jnp.int32),
            jnp.array((bottom[0], bottom[1], pivot[2]), dtype=jnp.int32),
            jnp.array((pivot[0], bottom[1], pivot[2]), dtype=jnp.int32),
            jnp.array((bottom[0], pivot[1], pivot[2]), dtype=jnp.int32),
            pivot,
        ),
        axis=0,
    )
    high = jnp.stack(
        (
            pivot,
            jnp.array((top[0], pivot[1], pivot[2]), dtype=jnp.int32),
            jnp.array((pivot[0], top[1], pivot[2]), dtype=jnp.int32),
            jnp.array((top[0], top[1], pivot[2]), dtype=jnp.int32),
            jnp.array((pivot[0], pivot[1], top[2]), dtype=jnp.int32),
            jnp.array((top[0], pivot[1], top[2]), dtype=jnp.int32),
            jnp.array((pivot[0], top[1], top[2]), dtype=jnp.int32),
            top,
        ),
        axis=0,
    )
    return low, high


@partial(jax.jit, static_argnames=("particle_count",))
def build_adaptive_octree_leaves(search: TreeNSearch, table: JaxCellOccupancy, particle_count: int) -> JaxOctreeLeaves:
    grid = search.grid
    max_nodes = search.max_octree_nodes
    node_bottom = jnp.zeros((max_nodes, 3), dtype=jnp.int32)
    node_top = jnp.zeros((max_nodes, 3), dtype=jnp.int32)
    leaf_bottom = jnp.zeros((max_nodes, 3), dtype=jnp.int32)
    leaf_top = jnp.zeros((max_nodes, 3), dtype=jnp.int32)
    leaf_valid = jnp.zeros(max_nodes, dtype=bool)
    node_top = node_top.at[0].set(grid.dims)

    active_cell_count = jnp.maximum(jnp.sum((table.counts > 0).astype(jnp.int32)), 1)
    avg_points_per_cell = jnp.asarray(particle_count, dtype=jnp.int32) // active_cell_count
    avg_points_per_cell = jnp.maximum(avg_points_per_cell, 1)

    def cond(carry: tuple[jnp.ndarray, ...]) -> jnp.ndarray:
        _, _, _, _, _, read_idx, write_idx, _, overflow = carry
        return (read_idx < write_idx) & (read_idx < max_nodes) & (overflow == 0)

    def body(carry: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
        node_bottom, node_top, leaf_bottom, leaf_top, leaf_valid, read_idx, write_idx, leaf_count, overflow = carry
        bottom = node_bottom[read_idx]
        top = node_top[read_idx]
        n_cells = _count_cells_in_node(search, table, bottom, top)
        width = top[0] - bottom[0]
        n_approx_points = n_cells * avg_points_per_cell
        make_leaf = (n_cells > 0) & (
            (width <= search.ghost_cell_count)
            | (n_cells <= search.max_cells_per_leaf)
            | (n_approx_points <= search.tree_recursion_cap)
            | (write_idx + 8 >= max_nodes)
        )
        split_node = (n_cells > 0) & ~make_leaf

        def leaf_case(args: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
            leaf_bottom, leaf_top, leaf_valid, write_idx, leaf_count, overflow = args
            has_space = leaf_count < max_nodes
            safe_leaf = jnp.minimum(leaf_count, max_nodes - 1)
            leaf_bottom = leaf_bottom.at[safe_leaf].set(jnp.where(has_space, bottom, leaf_bottom[safe_leaf]))
            leaf_top = leaf_top.at[safe_leaf].set(jnp.where(has_space, top, leaf_top[safe_leaf]))
            leaf_valid = leaf_valid.at[safe_leaf].set(has_space)
            return leaf_bottom, leaf_top, leaf_valid, write_idx, leaf_count + has_space.astype(jnp.int32), overflow + (~has_space).astype(jnp.int32)

        def split_case(args: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
            node_bottom, node_top, write_idx, overflow = args
            child_bottom, child_top = _octree_children(bottom, top)

            def add_child(child: int, inner: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
                node_bottom, node_top, write_idx, overflow = inner
                child_count = _count_cells_in_node(search, table, child_bottom[child], child_top[child])
                add = child_count > 0
                has_space = write_idx < max_nodes
                safe_write = jnp.minimum(write_idx, max_nodes - 1)
                should_write = add & has_space
                node_bottom = node_bottom.at[safe_write].set(jnp.where(should_write, child_bottom[child], node_bottom[safe_write]))
                node_top = node_top.at[safe_write].set(jnp.where(should_write, child_top[child], node_top[safe_write]))
                write_idx = write_idx + should_write.astype(jnp.int32)
                overflow = overflow + (add & ~has_space).astype(jnp.int32)
                return node_bottom, node_top, write_idx, overflow

            return jax.lax.fori_loop(0, 8, add_child, (node_bottom, node_top, write_idx, overflow))

        leaf_bottom, leaf_top, leaf_valid, write_idx, leaf_count, overflow = jax.lax.cond(
            make_leaf,
            leaf_case,
            lambda args: args,
            (leaf_bottom, leaf_top, leaf_valid, write_idx, leaf_count, overflow),
        )
        node_bottom, node_top, write_idx, overflow = jax.lax.cond(
            split_node,
            split_case,
            lambda args: args,
            (node_bottom, node_top, write_idx, overflow),
        )
        return node_bottom, node_top, leaf_bottom, leaf_top, leaf_valid, read_idx + 1, write_idx, leaf_count, overflow

    init = (
        node_bottom,
        node_top,
        leaf_bottom,
        leaf_top,
        leaf_valid,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(1, dtype=jnp.int32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(0, dtype=jnp.int32),
    )
    _, _, leaf_bottom, leaf_top, leaf_valid, _, write_idx, leaf_count, overflow = jax.lax.while_loop(cond, body, init)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    max_nodes_i = jnp.asarray(max_nodes, dtype=jnp.int32)
    overflow = (overflow + jnp.maximum(write_idx - max_nodes_i, zero_i) + jnp.maximum(leaf_count - max_nodes_i, zero_i)).astype(jnp.int32)
    return JaxOctreeLeaves(bottom=leaf_bottom, top=leaf_top, valid=leaf_valid, overflow_count=overflow)
