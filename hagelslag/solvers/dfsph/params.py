from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from ...boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData
from ...boundaries.jax_interface import BoundaryParticleData
from ...search.jax_neighbors import NeighborSearchBackend
from ...search.jax_utils import JaxSearchGrid


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class DFSPHParameters:
    neighbor_search: NeighborSearchBackend
    bender: Bender2019RuntimeData | Bender2019BoundarySet | None
    boundary_particles: BoundaryParticleData
    particle_count: int
    dtype: jnp.dtype
    density0: float
    fluid_volume: float
    support_radius: float
    particle_diameter: float
    particle_radius: float
    viscosity: float
    boundary_viscosity: float
    bender_constraint_tolerance: float
    bender_constraint_max_iterations: int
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
    active_particle_count: int | None = None

    @property
    def grid(self) -> JaxSearchGrid:
        return self.neighbor_search.grid

    @property
    def active_count(self) -> int:
        return self.particle_count if self.active_particle_count is None else int(self.active_particle_count)

    @property
    def has_inactive_padding(self) -> bool:
        return self.active_count != self.particle_count

    def particle_active_mask(self) -> jax.Array:
        return jnp.arange(self.particle_count, dtype=jnp.int32) < jnp.asarray(self.active_count, dtype=jnp.int32)

    def with_bender(self, bender: Bender2019RuntimeData | Bender2019BoundarySet | None) -> "DFSPHParameters":
        return replace(self, bender=bender)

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
                self.support_radius,
                self.particle_diameter,
                self.particle_radius,
                self.viscosity,
                self.boundary_viscosity,
                self.bender_constraint_tolerance,
                self.bender_constraint_max_iterations,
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
                self.active_particle_count,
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
            support_radius,
            particle_diameter,
            particle_radius,
            viscosity,
            boundary_viscosity,
            bender_constraint_tolerance,
            bender_constraint_max_iterations,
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
            active_particle_count,
        ) = aux_data
        return cls(
            neighbor_search=neighbor_search,
            bender=bender,
            boundary_particles=boundary_particles,
            particle_count=particle_count,
            dtype=dtype,
            density0=density0,
            fluid_volume=fluid_volume,
            support_radius=support_radius,
            particle_diameter=particle_diameter,
            particle_radius=particle_radius,
            viscosity=viscosity,
            boundary_viscosity=boundary_viscosity,
            bender_constraint_tolerance=bender_constraint_tolerance,
            bender_constraint_max_iterations=bender_constraint_max_iterations,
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
            active_particle_count=active_particle_count,
        )
