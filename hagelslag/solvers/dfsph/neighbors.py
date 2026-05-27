from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ...boundaries.jax_interface import accumulate_boundary_contributions, prepare_boundary_pairs
from ...search.jax_neighbors import build_fluid_neighbors
from ...search.jax_utils import (
    safe_candidate_indices,
    scatter_pair_scalar,
    scatter_pair_vector,
)
from ..kernels import cubic_kernel_gradient_and_value
from .params import DFSPHParameters


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class NeighborState:
    fluid_pair_i: jax.Array
    fluid_pair_j: jax.Array
    fluid_displacements: jax.Array
    fluid_volume_gradients: jax.Array
    fluid_visc_scales: jax.Array
    fluid_kernel_sum: jax.Array
    boundary_owner: jax.Array
    boundary_body_id: jax.Array
    boundary_valid: jax.Array
    boundary_displacements: jax.Array
    boundary_dist2: jax.Array
    boundary_volume_gradients: jax.Array
    boundary_volumes: jax.Array
    boundary_pair_velocities: jax.Array
    fluid_volume_grad_sum: jax.Array
    fluid_volume_grad_sq_sum: jax.Array
    boundary_grad_sum: jax.Array
    boundary_kernel_weighted_sum: jax.Array
    boundary_velocity_grad_sum: jax.Array
    total_neighbor_counts: jax.Array
    overflow_count: jax.Array

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], None]:
        return (
            (
                self.fluid_pair_i,
                self.fluid_pair_j,
                self.fluid_displacements,
                self.fluid_volume_gradients,
                self.fluid_visc_scales,
                self.fluid_kernel_sum,
                self.boundary_owner,
                self.boundary_body_id,
                self.boundary_valid,
                self.boundary_displacements,
                self.boundary_dist2,
                self.boundary_volume_gradients,
                self.boundary_volumes,
                self.boundary_pair_velocities,
                self.fluid_volume_grad_sum,
                self.fluid_volume_grad_sq_sum,
                self.boundary_grad_sum,
                self.boundary_kernel_weighted_sum,
                self.boundary_velocity_grad_sum,
                self.total_neighbor_counts,
                self.overflow_count,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array, ...]) -> "NeighborState":
        del aux_data
        return cls(*children)


def precompute_neighbors(params: DFSPHParameters, positions: jax.Array) -> NeighborState:
    particle_cell_ids, fluid_pairs = build_fluid_neighbors(
        params.neighbor_search,
        positions,
        params.max_fluid_pairs,
    )
    fluid_pair_i, fluid_pair_j = safe_candidate_indices(fluid_pairs)
    fluid_valid = fluid_pairs.valid
    fluid_mask = fluid_valid.astype(params.dtype)
    fluid_displacements = positions[fluid_pair_i] - positions[fluid_pair_j]
    fluid_dist2 = jnp.sum(fluid_displacements * fluid_displacements, axis=1)
    fluid_gradients, fluid_kernel_values = cubic_kernel_gradient_and_value(
        fluid_displacements,
        params.support_radius,
    )
    fluid_gradients *= fluid_mask[:, None]
    fluid_kernel_values *= fluid_mask
    fluid_volume_gradients = params.fluid_volume * fluid_gradients
    fluid_volume_grad_norm2 = jnp.sum(fluid_volume_gradients * fluid_volume_gradients, axis=1)
    h2 = params.support_radius * params.support_radius
    fluid_visc_scales = (
        fluid_mask
        * (10.0 * params.viscosity * params.density0)
        / (fluid_dist2 + 0.01 * h2)
    )

    fluid_features_i = jnp.concatenate(
        (
            fluid_kernel_values[:, None],
            fluid_volume_gradients,
            fluid_volume_grad_norm2[:, None],
            fluid_mask[:, None],
        ),
        axis=1,
    )
    fluid_features_j = jnp.concatenate(
        (
            fluid_kernel_values[:, None],
            -fluid_volume_gradients,
            fluid_volume_grad_norm2[:, None],
            fluid_mask[:, None],
        ),
        axis=1,
    )
    fluid_aggregates = scatter_pair_vector(
        params.particle_count,
        fluid_pair_i,
        fluid_pair_j,
        fluid_features_i,
        fluid_features_j,
    )
    fluid_kernel_sum = fluid_aggregates[:, 0]
    fluid_volume_grad_sum = fluid_aggregates[:, 1:4]
    fluid_volume_grad_sq_sum = fluid_aggregates[:, 4]
    fluid_counts = fluid_aggregates[:, 5].astype(jnp.int32)

    boundary = prepare_boundary_pairs(
        particle_count=params.particle_count,
        grid=params.grid,
        bender=params.bender,
        boundary_particles=params.boundary_particles,
        particle_cell_ids=particle_cell_ids,
        positions=positions,
        support_radius=params.support_radius,
        max_boundary_pairs=params.max_boundary_pairs,
    )
    (
        boundary_owner,
        boundary_body_id,
        boundary_valid,
        boundary_volumes,
        boundary_pair_velocities,
        boundary_displacements,
        boundary_overflow,
        boundary_particle_aligned,
    ) = boundary
    boundary_gradients, boundary_kernel_values = cubic_kernel_gradient_and_value(
        boundary_displacements,
        params.support_radius,
    )
    if params.use_bender_boundary:
        boundary_dist2 = jnp.zeros(boundary_displacements.shape[0], dtype=params.dtype)
    else:
        boundary_dist2 = jnp.sum(boundary_displacements * boundary_displacements, axis=1)
    boundary_mask = boundary_valid.astype(params.dtype)
    boundary_gradients *= boundary_mask[:, None]
    boundary_kernel_values *= boundary_mask
    boundary_volumes *= boundary_mask
    boundary_volume_gradients = boundary_volumes[:, None] * boundary_gradients
    boundary_velocity_grad = jnp.sum(boundary_pair_velocities * boundary_volume_gradients, axis=1)
    boundary_grad_sum, boundary_kernel_weighted_sum, boundary_velocity_grad_sum, boundary_counts = accumulate_boundary_contributions(
        particle_count=params.particle_count,
        owner=boundary_owner,
        valid=boundary_valid,
        volumes=boundary_volumes,
        kernel_values=boundary_kernel_values,
        volume_gradients=boundary_volume_gradients,
        velocity_grad=boundary_velocity_grad,
        particle_aligned=boundary_particle_aligned,
        dtype=params.dtype,
    )

    return NeighborState(
        fluid_pair_i=fluid_pair_i,
        fluid_pair_j=fluid_pair_j,
        fluid_displacements=fluid_displacements,
        fluid_volume_gradients=fluid_volume_gradients,
        fluid_visc_scales=fluid_visc_scales,
        fluid_kernel_sum=fluid_kernel_sum,
        boundary_owner=boundary_owner,
        boundary_body_id=boundary_body_id,
        boundary_valid=boundary_valid,
        boundary_displacements=boundary_displacements,
        boundary_dist2=boundary_dist2,
        boundary_volume_gradients=boundary_volume_gradients,
        boundary_volumes=boundary_volumes,
        boundary_pair_velocities=boundary_pair_velocities,
        fluid_volume_grad_sum=fluid_volume_grad_sum,
        fluid_volume_grad_sq_sum=fluid_volume_grad_sq_sum,
        boundary_grad_sum=boundary_grad_sum,
        boundary_kernel_weighted_sum=boundary_kernel_weighted_sum,
        boundary_velocity_grad_sum=boundary_velocity_grad_sum,
        total_neighbor_counts=fluid_counts + boundary_counts,
        overflow_count=fluid_pairs.overflow_count + boundary_overflow,
    )
