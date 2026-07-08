from __future__ import annotations

from dataclasses import dataclass

import jax

from ..search.jax_utils import JaxCellTable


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
