from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ...boundaries.bender2019 import bender_point_velocity, compute_bender_boundary_state
from ...search.jax_neighbors import build_fluid_neighbors
from ...search.jax_utils import (
    JaxPairCandidates,
    build_boundary_pair_candidates_for_particles,
    compact_pair_candidates,
    safe_candidate_indices,
    scatter_pair_scalar,
    scatter_pair_vector,
    scatter_owner_scalar,
    scatter_owner_vector,
)
from ..kernels import cubic_kernel_gradient_and_value
from .params import DFSPHParameters


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class NeighborState:
    fluid_pair_i: jax.Array
    fluid_pair_j: jax.Array
    fluid_valid: jax.Array
    fluid_displacements: jax.Array
    fluid_gradients: jax.Array
    fluid_visc_scales: jax.Array
    fluid_kernel_sum: jax.Array
    boundary_owner: jax.Array
    boundary_neighbor: jax.Array
    boundary_valid: jax.Array
    boundary_displacements: jax.Array
    boundary_dist2: jax.Array
    boundary_gradients: jax.Array
    boundary_kernel_values: jax.Array
    boundary_volumes: jax.Array
    boundary_pair_velocities: jax.Array
    boundary_visc_scales: jax.Array
    fluid_grad_sum: jax.Array
    fluid_grad_sq_sum: jax.Array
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
                self.fluid_valid,
                self.fluid_displacements,
                self.fluid_gradients,
                self.fluid_visc_scales,
                self.fluid_kernel_sum,
                self.boundary_owner,
                self.boundary_neighbor,
                self.boundary_valid,
                self.boundary_displacements,
                self.boundary_dist2,
                self.boundary_gradients,
                self.boundary_kernel_values,
                self.boundary_volumes,
                self.boundary_pair_velocities,
                self.boundary_visc_scales,
                self.fluid_grad_sum,
                self.fluid_grad_sq_sum,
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


def _prepare_bender_boundary(params: DFSPHParameters, positions: jax.Array) -> tuple[jax.Array, ...]:
    active, volumes, sample_positions, displacements = compute_bender_boundary_state(params.bender, positions)
    owner = jnp.arange(params.particle_count, dtype=jnp.int32)
    pair_velocities = bender_point_velocity(params.bender, sample_positions)
    overflow = jnp.array(0, dtype=jnp.int32)
    return owner, owner, active, volumes, sample_positions, pair_velocities, displacements, overflow


def _prepare_particle_boundary(params: DFSPHParameters, positions: jax.Array, particle_cell_ids: jax.Array) -> tuple[jax.Array, ...]:
    boundary_table = params.boundary_particles.table
    if boundary_table is None:
        raise ValueError("Particle boundary search requires a precomputed boundary cell table.")
    candidates = build_boundary_pair_candidates_for_particles(params.grid, boundary_table, particle_cell_ids)
    owner, neighbor = safe_candidate_indices(candidates)
    sample_positions = params.boundary_particles.positions[neighbor]
    displacements = positions[owner] - sample_positions
    dist2 = jnp.sum(displacements * displacements, axis=1)
    valid = candidates.valid & (dist2 <= params.support_radius * params.support_radius)
    candidates = compact_pair_candidates(
        JaxPairCandidates(i=candidates.i, j=candidates.j, valid=valid, overflow_count=candidates.overflow_count),
        params.max_boundary_pairs,
    )
    owner, neighbor = safe_candidate_indices(candidates)
    sample_positions = params.boundary_particles.positions[neighbor]
    volumes = params.boundary_particles.volumes[neighbor]
    displacements = positions[owner] - sample_positions
    valid = candidates.valid
    pair_velocities = jnp.zeros_like(displacements)
    volumes = jnp.where(valid, volumes, 0.0)
    return owner, neighbor, valid, volumes, sample_positions, pair_velocities, displacements, candidates.overflow_count


def precompute_neighbors(params: DFSPHParameters, positions: jax.Array) -> NeighborState:
    fluid_search = build_fluid_neighbors(
        params.neighbor_search,
        positions,
        params.max_fluid_pairs,
    )
    particle_cell_ids = fluid_search.table.cell_ids
    fluid_pairs = fluid_search.pairs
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
    h2 = params.support_radius * params.support_radius
    fluid_visc_scales = (
        fluid_mask
        * (10.0 * params.viscosity * params.particle_mass)
        / (fluid_dist2 + 0.01 * h2)
    )

    fluid_kernel_sum = scatter_pair_scalar(
        params.particle_count,
        fluid_pair_i,
        fluid_pair_j,
        fluid_kernel_values,
        fluid_kernel_values,
    )
    fluid_grad_sum = scatter_pair_vector(
        params.particle_count,
        fluid_pair_i,
        fluid_pair_j,
        fluid_gradients,
        -fluid_gradients,
    )
    fluid_grad_norm2 = jnp.sum(fluid_gradients * fluid_gradients, axis=1)
    fluid_grad_sq_sum = scatter_pair_scalar(
        params.particle_count,
        fluid_pair_i,
        fluid_pair_j,
        fluid_grad_norm2,
        fluid_grad_norm2,
    )
    fluid_counts = scatter_pair_scalar(
        params.particle_count,
        fluid_pair_i,
        fluid_pair_j,
        fluid_valid.astype(params.dtype),
        fluid_valid.astype(params.dtype),
    ).astype(jnp.int32)

    if params.use_bender_boundary:
        boundary = _prepare_bender_boundary(params, positions)
    else:
        boundary = _prepare_particle_boundary(params, positions, particle_cell_ids)

    (
        boundary_owner,
        boundary_neighbor,
        boundary_valid,
        boundary_volumes,
        _,
        boundary_pair_velocities,
        boundary_displacements,
        boundary_overflow,
    ) = boundary
    boundary_dist2 = jnp.sum(boundary_displacements * boundary_displacements, axis=1)
    boundary_gradients, boundary_kernel_values = cubic_kernel_gradient_and_value(
        boundary_displacements,
        params.support_radius,
    )
    boundary_mask = boundary_valid.astype(params.dtype)
    boundary_gradients *= boundary_mask[:, None]
    boundary_kernel_values *= boundary_mask
    boundary_volumes *= boundary_mask
    boundary_visc_scales = (
        10.0
        * params.boundary_viscosity
        * params.density0
        * boundary_volumes
        / (boundary_dist2 + 0.01 * h2)
    )
    weighted_boundary_grads = boundary_volumes[:, None] * boundary_gradients
    boundary_velocity_grad = boundary_volumes * jnp.einsum("ij,ij->i", boundary_pair_velocities, boundary_gradients)
    if params.use_bender_boundary:
        boundary_grad_sum = weighted_boundary_grads
        boundary_kernel_weighted_sum = boundary_volumes * boundary_kernel_values
        boundary_velocity_grad_sum = boundary_velocity_grad
        boundary_counts = boundary_valid.astype(jnp.int32)
    else:
        boundary_grad_sum = scatter_owner_vector(params.particle_count, boundary_owner, weighted_boundary_grads)
        boundary_kernel_weighted_sum = scatter_owner_scalar(
            params.particle_count,
            boundary_owner,
            boundary_volumes * boundary_kernel_values,
        )
        boundary_velocity_grad_sum = scatter_owner_scalar(
            params.particle_count,
            boundary_owner,
            boundary_velocity_grad,
        )
        boundary_counts = scatter_owner_scalar(params.particle_count, boundary_owner, boundary_valid.astype(params.dtype)).astype(jnp.int32)

    return NeighborState(
        fluid_pair_i=fluid_pair_i,
        fluid_pair_j=fluid_pair_j,
        fluid_valid=fluid_valid,
        fluid_displacements=fluid_displacements,
        fluid_gradients=fluid_gradients,
        fluid_visc_scales=fluid_visc_scales,
        fluid_kernel_sum=fluid_kernel_sum,
        boundary_owner=boundary_owner,
        boundary_neighbor=boundary_neighbor,
        boundary_valid=boundary_valid,
        boundary_displacements=boundary_displacements,
        boundary_dist2=boundary_dist2,
        boundary_gradients=boundary_gradients,
        boundary_kernel_values=boundary_kernel_values,
        boundary_volumes=boundary_volumes,
        boundary_pair_velocities=boundary_pair_velocities,
        boundary_visc_scales=boundary_visc_scales,
        fluid_grad_sum=fluid_grad_sum,
        fluid_grad_sq_sum=fluid_grad_sq_sum,
        boundary_grad_sum=boundary_grad_sum,
        boundary_kernel_weighted_sum=boundary_kernel_weighted_sum,
        boundary_velocity_grad_sum=boundary_velocity_grad_sum,
        total_neighbor_counts=fluid_counts + boundary_counts,
        overflow_count=fluid_pairs.overflow_count + boundary_overflow,
    )
