from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..runtime.config import RigidBodySimulationConfig
from .rigid_body import RigidBodyState


@dataclass(frozen=True, slots=True)
class RigidContactBody:
    """Geometry and mass data required by rigid contact, with no fluid map."""

    rigid_body: RigidBodyState
    box_min: jax.Array
    box_max: jax.Array
    surface_local_points: jax.Array
    surface_weights: jax.Array
    pair_local_points: jax.Array
    pair_weights: jax.Array
    closed_faces: tuple[bool, bool, bool, bool, bool, bool]


def build_rigid_contact_bodies(
    config: RigidBodySimulationConfig,
    dtype: jnp.dtype,
) -> tuple[RigidContactBody, ...]:
    domain_min = jnp.asarray(config.domain_min, dtype=dtype)
    domain_max = jnp.asarray(config.domain_max, dtype=dtype)
    container_state = RigidBodyState.identity_box(domain_min, domain_max)
    empty_points = jnp.empty((0, 3), dtype=dtype)
    empty_weights = jnp.empty((0,), dtype=dtype)
    container = RigidContactBody(
        rigid_body=container_state,
        box_min=domain_min - container_state.position,
        box_max=domain_max - container_state.position,
        surface_local_points=empty_points,
        surface_weights=empty_weights,
        pair_local_points=empty_points,
        pair_weights=empty_weights,
        closed_faces=(True, True, True, True, True, True),
    )
    dynamic: list[RigidContactBody] = []
    for definition in config.rigid_bodies:
        geometry = definition.geometry
        mass, inertia_inverse = geometry.mass_properties(definition.density, dtype)
        state = RigidBodyState.from_mass_properties(
            center=jnp.asarray(definition.center, dtype=dtype),
            mass=mass,
            body_inertia_inverse=inertia_inverse,
            rotation=None
            if definition.rotation is None
            else jnp.asarray(definition.rotation, dtype=dtype),
            velocity=jnp.asarray(definition.velocity, dtype=dtype),
            angular_velocity=jnp.asarray(definition.angular_velocity, dtype=dtype),
        )
        local_min, local_max = geometry.local_bounds(dtype)
        quadrature_points, quadrature_weights = geometry.surface_quadrature(dtype)
        witness_points = geometry.contact_witness_points(dtype)
        # Interior surface samples identify the correct deepest manifold after
        # finite overlap; exact witnesses retain the support extent for grazing
        # and vertex contacts.  Weights activate rows only--the LCP multiplier
        # itself is the integrated contact impulse.
        surface_points = jnp.concatenate((quadrature_points, witness_points), axis=0)
        surface_weights = jnp.concatenate(
            (
                quadrature_weights,
                jnp.ones((witness_points.shape[0],), dtype=dtype),
            ),
            axis=0,
        )
        pair_points, pair_weights = surface_points, surface_weights
        dynamic.append(
            RigidContactBody(
                rigid_body=state,
                box_min=local_min,
                box_max=local_max,
                surface_local_points=surface_points,
                surface_weights=surface_weights,
                pair_local_points=pair_points,
                pair_weights=pair_weights,
                closed_faces=(True, True, True, True, True, True),
            )
        )
    return (container, *dynamic)
