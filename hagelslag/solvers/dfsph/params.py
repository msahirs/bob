from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ...boundaries.bender2019 import Bender2019RuntimeData
from ...search.jax_neighbors import NeighborSearchBackend
from ...search.jax_utils import JaxCellTable, JaxSearchGrid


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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class DFSPHParameters:
    neighbor_search: NeighborSearchBackend
    bender: Bender2019RuntimeData | None
    boundary_particles: BoundaryParticleData
    particle_count: int
    dtype: jnp.dtype
    density0: float
    fluid_volume: float
    particle_mass: float
    support_radius: float
    particle_diameter: float
    particle_radius: float
    viscosity: float
    boundary_viscosity: float
    gravity: tuple[float, float, float]
    max_pressure_iterations: int
    max_divergence_iterations: int
    min_pressure_iterations: int
    min_divergence_iterations: int
    max_density_error_percent: float
    max_divergence_error_percent: float
    jacobi_omega: float
    enable_pressure_warmstart: bool
    enable_divergence_warmstart: bool
    cfl_factor: float
    cfl_min_time_step_size: float
    cfl_max_time_step_size: float
    use_bender_boundary: bool
    max_fluid_pairs: int
    max_boundary_pairs: int

    @property
    def grid(self) -> JaxSearchGrid:
        return self.neighbor_search.grid

    def tree_flatten(self) -> tuple[tuple[object, ...], tuple[object, ...]]:
        return (
            (
                self.neighbor_search,
                self.bender,
                self.boundary_particles,
            ),
            (
                self.particle_count,
                self.dtype,
                self.density0,
                self.fluid_volume,
                self.particle_mass,
                self.support_radius,
                self.particle_diameter,
                self.particle_radius,
                self.viscosity,
                self.boundary_viscosity,
                self.gravity,
                self.max_pressure_iterations,
                self.max_divergence_iterations,
                self.min_pressure_iterations,
                self.min_divergence_iterations,
                self.max_density_error_percent,
                self.max_divergence_error_percent,
                self.jacobi_omega,
                self.enable_pressure_warmstart,
                self.enable_divergence_warmstart,
                self.cfl_factor,
                self.cfl_min_time_step_size,
                self.cfl_max_time_step_size,
                self.use_bender_boundary,
                self.max_fluid_pairs,
                self.max_boundary_pairs,
            ),
        )

    @classmethod
    def tree_unflatten(cls, aux_data: tuple[object, ...], children: tuple[object, ...]) -> "DFSPHParameters":
        neighbor_search, bender, boundary_particles = children
        (
            particle_count,
            dtype,
            density0,
            fluid_volume,
            particle_mass,
            support_radius,
            particle_diameter,
            particle_radius,
            viscosity,
            boundary_viscosity,
            gravity,
            max_pressure_iterations,
            max_divergence_iterations,
            min_pressure_iterations,
            min_divergence_iterations,
            max_density_error_percent,
            max_divergence_error_percent,
            jacobi_omega,
            enable_pressure_warmstart,
            enable_divergence_warmstart,
            cfl_factor,
            cfl_min_time_step_size,
            cfl_max_time_step_size,
            use_bender_boundary,
            max_fluid_pairs,
            max_boundary_pairs,
        ) = aux_data
        return cls(
            neighbor_search=neighbor_search,
            bender=bender,
            boundary_particles=boundary_particles,
            particle_count=particle_count,
            dtype=dtype,
            density0=density0,
            fluid_volume=fluid_volume,
            particle_mass=particle_mass,
            support_radius=support_radius,
            particle_diameter=particle_diameter,
            particle_radius=particle_radius,
            viscosity=viscosity,
            boundary_viscosity=boundary_viscosity,
            gravity=gravity,
            max_pressure_iterations=max_pressure_iterations,
            max_divergence_iterations=max_divergence_iterations,
            min_pressure_iterations=min_pressure_iterations,
            min_divergence_iterations=min_divergence_iterations,
            max_density_error_percent=max_density_error_percent,
            max_divergence_error_percent=max_divergence_error_percent,
            jacobi_omega=jacobi_omega,
            enable_pressure_warmstart=enable_pressure_warmstart,
            enable_divergence_warmstart=enable_divergence_warmstart,
            cfl_factor=cfl_factor,
            cfl_min_time_step_size=cfl_min_time_step_size,
            cfl_max_time_step_size=cfl_max_time_step_size,
            use_bender_boundary=use_bender_boundary,
            max_fluid_pairs=max_fluid_pairs,
            max_boundary_pairs=max_boundary_pairs,
        )
