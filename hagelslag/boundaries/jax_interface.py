from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..search.jax_utils import (
    JaxCellTable,
    JaxPairCandidates,
    build_boundary_pair_candidates_for_particles,
    compact_pair_candidates,
    safe_candidate_indices,
    scatter_owner_scalar,
    scatter_owner_vector,
)
from .bender2019 import Bender2019BoundarySet, Bender2019RuntimeData, bender_point_velocity_local, compute_bender_boundary_state


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class BoundaryParticleData:
    positions: jax.Array
    volumes: jax.Array
    table: JaxCellTable | None
    has_particles: bool

    def tree_flatten(self) -> tuple[tuple[jax.Array, jax.Array, JaxCellTable | None], bool]:
        return (self.positions, self.volumes, self.table), self.has_particles

    @classmethod
    def tree_unflatten(cls, aux_data: bool, children: tuple[jax.Array, jax.Array, JaxCellTable | None]) -> "BoundaryParticleData":
        return cls(positions=children[0], volumes=children[1], table=children[2], has_particles=aux_data)


def _prepare_bender_pairs(
    particle_count: int,
    active_particle_count: int,
    bender: Bender2019RuntimeData,
    positions: jax.Array,
    max_boundary_pairs: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, bool]:
    valid, volumes, local_sample_positions, displacements = compute_bender_boundary_state(bender, positions)
    active = jnp.arange(particle_count, dtype=jnp.int32) < jnp.asarray(active_particle_count, dtype=jnp.int32)
    valid = valid & active
    if bender.rigid_body.dynamic:
        pair_velocities = bender_point_velocity_local(bender, local_sample_positions)
    else:
        pair_velocities = jnp.zeros_like(local_sample_positions)
    owner = jnp.arange(particle_count, dtype=jnp.int32)
    candidates = compact_pair_candidates(
        JaxPairCandidates(
            i=owner,
            j=jnp.zeros(particle_count, dtype=jnp.int32),
            valid=valid,
            overflow_count=jnp.asarray(0, dtype=jnp.int32),
        ),
        max_boundary_pairs,
    )
    owner = candidates.i
    valid = candidates.valid
    volumes = jnp.where(valid, volumes[owner], 0.0)
    pair_velocities = jnp.where(valid[:, None], pair_velocities[owner], 0.0)
    displacements = jnp.where(valid[:, None], displacements[owner], 0.0)
    return (
        owner,
        jnp.zeros_like(owner),
        valid,
        volumes,
        pair_velocities,
        displacements,
        candidates.overflow_count,
        False,
    )


def _prepare_bender_set_pairs(
    particle_count: int,
    active_particle_count: int,
    bender: Bender2019BoundarySet,
    positions: jax.Array,
    max_boundary_pairs: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, bool]:
    owners = []
    body_ids = []
    valids = []
    volumes = []
    pair_velocities = []
    displacements = []
    owner = jnp.arange(particle_count, dtype=jnp.int32)
    active = owner < jnp.asarray(active_particle_count, dtype=jnp.int32)
    active_positions_min = jnp.min(jnp.where(active[:, None], positions, jnp.inf), axis=0)
    active_positions_max = jnp.max(jnp.where(active[:, None], positions, -jnp.inf), axis=0)
    for body_index, body in enumerate(bender.bodies):
        local_extent = jnp.maximum(jnp.abs(body.box_min), jnp.abs(body.box_max))
        support_extent = jnp.linalg.norm(local_extent) + jnp.asarray(body.support_radius, dtype=positions.dtype)
        body_min = body.rigid_body.position - support_extent
        body_max = body.rigid_body.position + support_extent
        overlaps = jnp.all(active_positions_max >= body_min) & jnp.all(active_positions_min <= body_max)

        def compute_body_pairs(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            body_valid, body_volume, body_local_sample_positions, body_displacement = compute_bender_boundary_state(body, positions)
            if body.rigid_body.dynamic:
                body_pair_velocity = bender_point_velocity_local(body, body_local_sample_positions)
            else:
                body_pair_velocity = jnp.zeros_like(body_local_sample_positions)
            return body_valid, body_volume, body_displacement, body_pair_velocity

        def empty_body_pairs(_: None) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return (
                jnp.zeros(particle_count, dtype=bool),
                jnp.zeros(particle_count, dtype=positions.dtype),
                jnp.zeros((particle_count, 3), dtype=positions.dtype),
                jnp.zeros((particle_count, 3), dtype=positions.dtype),
            )

        valid, volume, displacement, pair_velocity = jax.lax.cond(overlaps, compute_body_pairs, empty_body_pairs, None)
        valid = valid & active
        volume = jnp.where(active, volume, 0.0)
        displacement = jnp.where(active[:, None], displacement, 0.0)
        owners.append(owner)
        body_ids.append(jnp.full(particle_count, body_index, dtype=jnp.int32))
        valids.append(valid)
        volumes.append(volume)
        pair_velocities.append(pair_velocity)
        displacements.append(displacement)
    full_owner = jnp.concatenate(tuple(owners), axis=0)
    full_body_id = jnp.concatenate(tuple(body_ids), axis=0)
    full_valid = jnp.concatenate(tuple(valids), axis=0)
    full_volumes = jnp.concatenate(tuple(volumes), axis=0)
    full_pair_velocities = jnp.concatenate(tuple(pair_velocities), axis=0)
    full_displacements = jnp.concatenate(tuple(displacements), axis=0)
    candidates = compact_pair_candidates(
        JaxPairCandidates(
            i=jnp.arange(full_owner.shape[0], dtype=jnp.int32),
            j=jnp.zeros(full_owner.shape[0], dtype=jnp.int32),
            valid=full_valid,
            overflow_count=jnp.asarray(0, dtype=jnp.int32),
        ),
        max_boundary_pairs,
    )
    packed = candidates.i
    valid = candidates.valid
    return (
        jnp.where(valid, full_owner[packed], 0).astype(jnp.int32),
        jnp.where(valid, full_body_id[packed], 0).astype(jnp.int32),
        valid,
        jnp.where(valid, full_volumes[packed], 0.0),
        jnp.where(valid[:, None], full_pair_velocities[packed], 0.0),
        jnp.where(valid[:, None], full_displacements[packed], 0.0),
        candidates.overflow_count,
        False,
    )


def _prepare_particle_pairs(
    grid,
    boundary_particles: BoundaryParticleData,
    particle_cell_ids: jax.Array,
    positions: jax.Array,
    support_radius: float,
    max_boundary_pairs: int,
    active_particle_count: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, bool]:
    boundary_table = boundary_particles.table
    if boundary_table is None:
        raise ValueError("Particle boundary search requires a precomputed boundary cell table.")
    candidates = build_boundary_pair_candidates_for_particles(grid, boundary_table, particle_cell_ids)
    owner, neighbor = safe_candidate_indices(candidates)
    sample_positions = boundary_particles.positions[neighbor]
    displacements = positions[owner] - sample_positions
    dist2 = jnp.sum(displacements * displacements, axis=1)
    valid = candidates.valid & (owner < jnp.asarray(active_particle_count, dtype=jnp.int32)) & (dist2 <= support_radius * support_radius)
    candidates = compact_pair_candidates(
        JaxPairCandidates(i=candidates.i, j=candidates.j, valid=valid, overflow_count=candidates.overflow_count),
        max_boundary_pairs,
    )
    owner, neighbor = safe_candidate_indices(candidates)
    sample_positions = boundary_particles.positions[neighbor]
    volumes = boundary_particles.volumes[neighbor]
    displacements = positions[owner] - sample_positions
    valid = candidates.valid
    volumes = jnp.where(valid, volumes, 0.0)
    return (
        owner,
        jnp.zeros_like(owner),
        valid,
        volumes,
        jnp.zeros_like(displacements),
        displacements,
        candidates.overflow_count,
        False,
    )


def prepare_boundary_pairs(
    *,
    particle_count: int,
    active_particle_count: int,
    grid,
    bender: Bender2019RuntimeData | Bender2019BoundarySet | None,
    boundary_particles: BoundaryParticleData,
    particle_cell_ids: jax.Array,
    positions: jax.Array,
    support_radius: float,
    max_boundary_pairs: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, bool]:
    if bender is not None:
        if isinstance(bender, Bender2019BoundarySet):
            return _prepare_bender_set_pairs(particle_count, active_particle_count, bender, positions, max_boundary_pairs)
        return _prepare_bender_pairs(particle_count, active_particle_count, bender, positions, max_boundary_pairs)
    return _prepare_particle_pairs(
        grid,
        boundary_particles,
        particle_cell_ids,
        positions,
        support_radius,
        max_boundary_pairs,
        active_particle_count,
    )


def accumulate_boundary_contributions(
    *,
    particle_count: int,
    owner: jax.Array,
    valid: jax.Array,
    volumes: jax.Array,
    kernel_values: jax.Array,
    volume_gradients: jax.Array,
    velocity_grad: jax.Array,
    particle_aligned: bool,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    if particle_aligned:
        return (
            volume_gradients,
            volumes * kernel_values,
            velocity_grad,
            valid.astype(jnp.int32),
        )
    return (
        scatter_owner_vector(particle_count, owner, volume_gradients),
        scatter_owner_scalar(
            particle_count,
            owner,
            volumes * kernel_values,
        ),
        scatter_owner_scalar(
            particle_count,
            owner,
            velocity_grad,
        ),
        scatter_owner_scalar(particle_count, owner, valid.astype(dtype)).astype(jnp.int32),
    )
