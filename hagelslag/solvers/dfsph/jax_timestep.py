from __future__ import annotations

from dataclasses import replace
from math import ceil
from time import perf_counter

from ...runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import jax.numpy as jnp

from ...boundaries.factory import create_boundary_model
from ...boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData
from ...boundaries.jax_interface import BoundaryParticleData
from ...geometry.fluid_block import make_fluid_block
from ...runtime.config import DamBreakConfig
from ...runtime.domain_decomposition import DomainDecomposition
from ...runtime.jax_execution import JaxExecution, configure_compilation_cache
from ...runtime.mpi import MpiRuntime
from ...runtime.particle_exchange import NEIGHBOR_OFFSETS, allreduce_min, exchange_halo_particles, migrate_owned_particles
from ...runtime.state import SimulationState
from ...search.jax_neighbors import create_neighbor_search
from ...search.jax_utils import build_cell_table, compute_zsort_order_masked, lattice_cell_capacity
from .operators import (
    compute_aij_pj,
    compute_density_change,
    compute_densities,
    compute_factors,
    compute_pressure_accel,
    compute_pressure_accel_and_aij,
    divergence_solve,
    pressure_solve,
)
from .params import DFSPHParameters
from .neighbors import NeighborState
from .report import DFSPHStepReport, SolverIterationReport
from .simulation_data import DFSPHSimulationData
from ...search.cns import CompactNSearch as HostNeighborSearch
from ...search.jax_utils import deterministic_pairs_per_particle
from .step import make_neighbors_function, make_step_function


class DFSPH:
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        configure_compilation_cache(
            self.config.jax_compilation_cache_dir,
            self.config.jax_persistent_cache_min_compile_time_secs,
        )
        self.mpi = MpiRuntime.create()
        self.execution = JaxExecution.create()
        self.dtype = jnp.asarray(self.config.dt).dtype
        initial_positions = jnp.asarray(make_fluid_block(self.config), dtype=self.dtype)
        self.global_active_particle_count = int(initial_positions.shape[0])
        self.decomposition = DomainDecomposition.from_config(self.config, self.mpi)
        self.distributed = bool(self.mpi.enabled)
        self.owner_capacity = self._choose_owner_capacity(initial_positions)
        self.halo_capacity = len(NEIGHBOR_OFFSETS) * int(self.config.mpi_halo_capacity_per_neighbor) if self.distributed else 0
        self.active_particle_count = self.owner_capacity
        self.particle_capacity = self.owner_capacity + self.halo_capacity
        owner_positions, owner_valid = self._pack_initial_owner_positions(initial_positions)
        self._owner_valid_mask = self.execution.put_particles(owner_valid)
        self._active_mask = self.execution.put_particles(
            jnp.concatenate((owner_valid, jnp.zeros(self.halo_capacity, dtype=bool)), axis=0)
        )
        self._positions = self.execution.put_particles(
            jnp.concatenate((owner_positions, self._inactive_positions(self.halo_capacity, self.owner_capacity)), axis=0)
        )
        self._velocities = self.execution.put_particles(jnp.zeros((self.particle_capacity, 3), dtype=self.dtype))
        self._densities = self.execution.put_particles(
            jnp.full(self.particle_capacity, self.config.density0, dtype=self.dtype)
        )
        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.particle_capacity)
        self.boundary_positions = self.execution.put_replicated(jnp.asarray(self.boundary_model.sample_positions, dtype=self.dtype))
        self.boundary_volumes = self.execution.put_replicated(jnp.asarray(self.boundary_model.sample_volumes, dtype=self.dtype))
        self.neighbor_search = create_neighbor_search(self.config)
        self.grid = self.neighbor_search.grid

        use_bender = self.config.boundary_method == "bender2019"
        bender = Bender2019RuntimeData.from_boundary_model(self.boundary_model, self.dtype) if use_bender else None
        boundary_max_particles_per_cell = lattice_cell_capacity(
            self.grid.cell_size,
            self.config.boundary_spacing,
            self.config.boundary_max_particles_per_cell,
        )
        boundary_table = (
            None
            if use_bender or self.boundary_positions.shape[0] == 0
            else build_cell_table(
                self.grid,
                self.boundary_positions,
                boundary_max_particles_per_cell,
            )
        )
        support_radius = self.config.support_radius
        if support_radius is None:
            raise RuntimeError("support_radius must be initialized in DamBreakConfig")
        gravity = self.config.gravity

        # Fixed-shape fluid-pair buffer sized from the deterministic close-packing bound.
        # No runtime probe: incompressible flow cannot exceed active_count times this
        # kernel-derived pairs-per-particle bound under the configured compression margin.
        fluid_search_capacity = self.particle_capacity if self.distributed else self.active_particle_count
        self.max_pairs_per_particle = deterministic_pairs_per_particle(
            float(support_radius), self.config.spacing_vec, 1.1
        )
        max_fluid_pairs = self._round_up_to_multiple(
            max(1, fluid_search_capacity * self.max_pairs_per_particle),
            self.execution.device_count,
        )
        # Each particle contributes at most one boundary sample per bender body, so the
        # exact boundary-pair bound is active_count * body_count (no probe needed).
        max_boundary_pairs = (
            max(1, self.active_particle_count * self._bender_body_count(bender))
            if use_bender
            else max(1, self.active_particle_count * int(self.config.boundary_max_pairs_per_particle))
        )
        max_boundary_pairs = self._round_up_to_multiple(max_boundary_pairs, self.execution.device_count)
        self._params = DFSPHParameters(
            neighbor_search=self.neighbor_search,
            bender=bender,
            boundary_particles=BoundaryParticleData(
                positions=self.boundary_positions,
                volumes=self.boundary_volumes,
                table=boundary_table,
                has_particles=not use_bender and self.boundary_positions.shape[0] > 0,
            ),
            particle_count=self.particle_capacity,
            dtype=self.dtype,
            density0=float(self.config.density0),
            fluid_volume=float(self.config.fluid_volume),
            support_radius=float(support_radius),
            particle_diameter=float(self.config.particle_diameter),
            particle_radius=float(self.config.particle_radius),
            viscosity=float(self.config.viscosity),
            boundary_viscosity=float(self.config.boundary_viscosity),
            bender_constraint_tolerance=float(self.config.bender_constraint_tolerance),
            bender_constraint_max_iterations=int(self.config.bender_constraint_max_iterations),
            gravity=(float(gravity[0]), float(gravity[1]), float(gravity[2])),
            max_pressure_iterations=int(self.config.max_pressure_iterations),
            max_divergence_iterations=int(self.config.max_divergence_iterations),
            min_pressure_iterations=int(self.config.min_pressure_iterations),
            min_divergence_iterations=int(self.config.min_divergence_iterations),
            max_density_error_percent=float(self.config.max_density_error_percent),
            max_divergence_error_percent=float(self.config.max_divergence_error_percent),
            jacobi_omega=float(self.config.jacobi_omega),
            enable_pressure_warmstart=bool(self.config.enable_pressure_warmstart),
            enable_divergence_warmstart=bool(self.config.enable_divergence_warmstart),
            cfl_factor=float(self.config.cfl_factor),
            cfl_min_time_step_size=float(self.config.cfl_min_time_step_size),
            cfl_max_time_step_size=float(self.config.cfl_max_time_step_size),
            use_bender_boundary=use_bender,
            max_fluid_pairs=max_fluid_pairs,
            max_boundary_pairs=max_boundary_pairs,
            active_particle_count=self.active_particle_count,
        )
        self.dt = jnp.asarray(self.config.dt, dtype=self.dtype)
        self.simulation_data = DFSPHSimulationData.allocate(self.particle_capacity, self.dtype)
        self.simulation_data = DFSPHSimulationData(
            density_adv=self.execution.put_particles(self.simulation_data.density_adv),
            factors=self.execution.put_particles(self.simulation_data.factors),
            pressure_accel=self.execution.put_particles(self.simulation_data.pressure_accel),
            pressure_rho2=self.execution.put_particles(self.simulation_data.pressure_rho2),
            pressure_rho2_v=self.execution.put_particles(self.simulation_data.pressure_rho2_v),
        )
        # One neighbour search: CompactNSearch on the host (cell size = h, OpenMP, dynamic
        # arrays so it can never overflow). The fluid pair buffer is sized ONCE from the
        # kernel (unique-pair count x a compression margin) so the jitted solve compiles a
        # single time and never recompiles, and the scatters stay tight. CompactNSearch
        # reports the exact pair count each step and we assert it fits the buffer.
        self.max_fluid_pairs = max(1, fluid_search_capacity * self.max_pairs_per_particle)
        self._search = HostNeighborSearch(float(support_radius), self.max_fluid_pairs)
        # Compiled lazily on first use, once the scene (boundaries included) is final, so
        # the one step compiles exactly once.
        self._step_fn = None
        self._neighbors_fn = None
        self._zsort_fn = jax.jit(lambda positions: compute_zsort_order_masked(self.grid, positions, self.active_particle_count))
        self._neighbor_state: NeighborState | None = None
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}
        self._step_index = 0
        if not self.distributed:
            self._apply_zsort()

    def _choose_owner_capacity(self, initial_positions: jax.Array) -> int:
        if not self.distributed:
            return self._round_up_to_multiple(self.global_active_particle_count, self.execution.device_count)
        owner_mask = self.decomposition.owned_mask(initial_positions)
        local_count = int(jax.device_get(jnp.sum(owner_mask.astype(jnp.int32))))
        max_local_count = int(self.mpi.allreduce_max(local_count))
        average_count = int(ceil(self.global_active_particle_count / max(int(self.mpi.size), 1)))
        base_count = max(max_local_count, average_count, 1)
        capacity = int(ceil(base_count * float(self.config.mpi_owner_capacity_factor)))
        return self._round_up_to_multiple(capacity, self.execution.device_count)

    def _inactive_positions(self, count: int, offset: int = 0) -> jax.Array:
        if count <= 0:
            return jnp.empty((0, 3), dtype=self.dtype)
        support_radius = float(self.config.support_radius or self.config.particle_diameter)
        slots = jnp.arange(int(offset), int(offset) + int(count), dtype=self.dtype)
        far = jnp.asarray(
            (
                float(self.config.domain_max[0]) + 16.0 * support_radius,
                float(self.config.domain_max[1]) + 16.0 * support_radius,
                float(self.config.domain_max[2]) + 16.0 * support_radius,
            ),
            dtype=self.dtype,
        )
        spacing = jnp.asarray(4.0 * support_radius, dtype=self.dtype)
        return far[None, :] + jnp.stack((slots * spacing, jnp.zeros_like(slots), jnp.zeros_like(slots)), axis=1)

    def _pack_initial_owner_positions(self, initial_positions: jax.Array) -> tuple[jax.Array, jax.Array]:
        if self.distributed:
            owner_mask = self.decomposition.owned_mask(initial_positions)
            owner_count = jnp.sum(owner_mask.astype(jnp.int32))
            indices = jnp.nonzero(owner_mask, size=self.owner_capacity, fill_value=0)[0].astype(jnp.int32)
            valid = jnp.arange(self.owner_capacity, dtype=jnp.int32) < owner_count
            positions = jnp.where(valid[:, None], initial_positions[indices], self._inactive_positions(self.owner_capacity))
            return positions, valid
        valid = jnp.arange(self.owner_capacity, dtype=jnp.int32) < jnp.asarray(self.global_active_particle_count, dtype=jnp.int32)
        positions = self._pad_particle_array(initial_positions, fill_value=0.0, repeat_last=True)
        return positions, valid

    @staticmethod
    def _round_up_to_multiple(value: int, multiple: int) -> int:
        multiple = max(int(multiple), 1)
        value = int(value)
        return ((value + multiple - 1) // multiple) * multiple

    def _pad_particle_array(self, values: jax.Array, *, fill_value: float, repeat_last: bool = False) -> jax.Array:
        values = jnp.asarray(values, dtype=self.dtype)
        missing = self.particle_capacity - int(values.shape[0])
        if missing <= 0:
            return values
        pad_shape = (missing,) + tuple(values.shape[1:])
        fill = jnp.asarray(fill_value, dtype=values.dtype)
        if repeat_last and values.ndim > 1 and int(values.shape[0]) > 0:
            padding = jnp.broadcast_to(values[-1], pad_shape)
        else:
            padding = jnp.full(pad_shape, fill, dtype=values.dtype)
        return jnp.concatenate((values, padding), axis=0)

    def _trim_particles(self, values: jax.Array) -> jax.Array:
        return jnp.asarray(values)[: self.active_particle_count]

    @property
    def positions(self) -> jax.Array:
        return self._trim_particles(self._positions)

    @positions.setter
    def positions(self, value: jax.Array) -> None:
        self._positions = self.execution.put_particles(self._pad_particle_array(value, fill_value=0.0, repeat_last=True))

    @property
    def velocities(self) -> jax.Array:
        return self._trim_particles(self._velocities)

    @velocities.setter
    def velocities(self, value: jax.Array) -> None:
        self._velocities = self.execution.put_particles(self._pad_particle_array(value, fill_value=0.0))

    @property
    def densities(self) -> jax.Array:
        return self._trim_particles(self._densities)

    @densities.setter
    def densities(self, value: jax.Array) -> None:
        self._densities = self.execution.put_particles(self._pad_particle_array(value, fill_value=self.config.density0))

    @staticmethod
    def _bender_body_count(bender: object) -> int:
        return len(getattr(bender, "bodies", (bender,))) if bender is not None else 0

    def _set_bender_runtime(self, bender: Bender2019RuntimeData | Bender2019BoundarySet | None) -> None:
        max_boundary_pairs = self._params.max_boundary_pairs
        if self._params.use_bender_boundary:
            current_body_count = self._bender_body_count(self._params.bender)
            next_body_count = self._bender_body_count(bender)
            if next_body_count != current_body_count:
                # Exact bound: at most one boundary sample per particle per body.
                max_boundary_pairs = max(1, self.active_particle_count * next_body_count)
            max_boundary_pairs = self._round_up_to_multiple(max_boundary_pairs, self.execution.device_count)
        rebuild = max_boundary_pairs != self._params.max_boundary_pairs
        self._params = replace(self._params.with_bender(bender), max_boundary_pairs=max_boundary_pairs)
        if rebuild:
            self._step_fn = None
            self._neighbors_fn = None
        if bender is not None:
            self.boundary_model.rigid_body = bender.rigid_body

    def _ensure_compiled(self) -> None:
        if self._step_fn is None:
            self._step_fn = make_step_function(self._params, self.execution)
            self._neighbors_fn = make_neighbors_function(self._params, self.execution)

    def _find_pairs(self) -> tuple[jax.Array, jax.Array, jax.Array]:
        if self.distributed:
            return self._search.find_pairs(self._positions)
        return self._search.find_pairs(self._positions[: self.active_particle_count])

    def _refresh_halos(self) -> None:
        if not self.distributed:
            return
        owner_slice = slice(0, self.owner_capacity)
        halo_slice = slice(self.owner_capacity, self.particle_capacity)
        halo = exchange_halo_particles(
            self.mpi,
            self.decomposition,
            self._positions[owner_slice],
            self._velocities[owner_slice],
            self._densities[owner_slice],
            self.simulation_data.pressure_rho2[owner_slice],
            self.simulation_data.pressure_rho2_v[owner_slice],
            capacity_per_neighbor=int(self.config.mpi_halo_capacity_per_neighbor),
        )
        valid = halo.valid
        inactive = self._inactive_positions(self.halo_capacity, self.owner_capacity)
        self._positions = self._positions.at[halo_slice].set(jnp.where(valid[:, None], halo.positions, inactive))
        self._velocities = self._velocities.at[halo_slice].set(jnp.where(valid[:, None], halo.velocities, 0.0))
        self._densities = self._densities.at[halo_slice].set(jnp.where(valid, halo.densities, self.config.density0))
        self.simulation_data.pressure_rho2 = self.simulation_data.pressure_rho2.at[halo_slice].set(
            jnp.where(valid, halo.pressure_rho2, 0.0)
        )
        self.simulation_data.pressure_rho2_v = self.simulation_data.pressure_rho2_v.at[halo_slice].set(
            jnp.where(valid, halo.pressure_rho2_v, 0.0)
        )
        self._active_mask = self.execution.put_particles(
            jnp.concatenate((self._owner_valid_mask, jnp.zeros(self.halo_capacity, dtype=bool)), axis=0)
        )

    def _migrate_owners(self) -> None:
        if not self.distributed:
            return
        owner_slice = slice(0, self.owner_capacity)
        halo_slice = slice(self.owner_capacity, self.particle_capacity)
        migration = migrate_owned_particles(
            self.mpi,
            self.decomposition,
            self._positions[owner_slice],
            self._velocities[owner_slice],
            self._densities[owner_slice],
            self.simulation_data.pressure_rho2[owner_slice],
            self.simulation_data.pressure_rho2_v[owner_slice],
            self._owner_valid_mask,
            owner_capacity=self.owner_capacity,
            capacity_per_rank=self.owner_capacity,
        )
        valid = migration.valid
        self._owner_valid_mask = self.execution.put_particles(valid)
        self._positions = self._positions.at[owner_slice].set(
            jnp.where(valid[:, None], migration.positions, self._inactive_positions(self.owner_capacity))
        )
        self._velocities = self._velocities.at[owner_slice].set(jnp.where(valid[:, None], migration.velocities, 0.0))
        self._densities = self._densities.at[owner_slice].set(jnp.where(valid, migration.densities, self.config.density0))
        self.simulation_data.pressure_rho2 = self.simulation_data.pressure_rho2.at[owner_slice].set(
            jnp.where(valid, migration.pressure_rho2, 0.0)
        )
        self.simulation_data.pressure_rho2_v = self.simulation_data.pressure_rho2_v.at[owner_slice].set(
            jnp.where(valid, migration.pressure_rho2_v, 0.0)
        )
        self._positions = self._positions.at[halo_slice].set(self._inactive_positions(self.halo_capacity, self.owner_capacity))
        self._velocities = self._velocities.at[halo_slice].set(0.0)
        self._densities = self._densities.at[halo_slice].set(self.config.density0)
        self.simulation_data.pressure_rho2 = self.simulation_data.pressure_rho2.at[halo_slice].set(0.0)
        self.simulation_data.pressure_rho2_v = self.simulation_data.pressure_rho2_v.at[halo_slice].set(0.0)
        self._active_mask = self.execution.put_particles(
            jnp.concatenate((self._owner_valid_mask, jnp.zeros(self.halo_capacity, dtype=bool)), axis=0)
        )

    def _find_neighbors(self) -> None:
        self._ensure_compiled()
        self._refresh_halos()
        fluid_i, fluid_j, valid = self._find_pairs()
        self._neighbor_state = self._neighbors_fn(self._positions, self._active_mask, fluid_i, fluid_j, valid)

    def _require_neighbors(self) -> NeighborState:
        if self._neighbor_state is None:
            self._find_neighbors()
        return self._neighbor_state

    def compute_densities(self) -> jax.Array:
        return self._trim_particles(compute_densities(self._params, self._require_neighbors(), self._active_mask))

    def compute_factors(self) -> jax.Array:
        return self._trim_particles(compute_factors(self._params, self._require_neighbors()))

    def compute_density_change(self, velocities: jax.Array) -> jax.Array:
        padded_velocities = self._pad_particle_array(jnp.asarray(velocities, dtype=self.dtype), fill_value=0.0)
        active = self._active_mask
        return self._trim_particles(compute_density_change(self._params, self._require_neighbors(), padded_velocities, active))

    def compute_pressure_accel(self, pressure_rho2: jax.Array) -> jax.Array:
        padded_pressure = self._pad_particle_array(jnp.asarray(pressure_rho2, dtype=self.dtype), fill_value=0.0)
        active = self._active_mask
        return self._trim_particles(compute_pressure_accel(self._params, self._require_neighbors(), padded_pressure, active))

    def compute_aij_pj(self, accel: jax.Array) -> jax.Array:
        padded_accel = self._pad_particle_array(jnp.asarray(accel, dtype=self.dtype), fill_value=0.0)
        return self._trim_particles(compute_aij_pj(self._params, self._require_neighbors(), padded_accel))

    def _divergence_solve(self) -> tuple[int, list[float], float]:
        self._velocities, _pressure, self.simulation_data.pressure_rho2_v, iterations, residual, actual = divergence_solve(
            self._params,
            self._require_neighbors(),
            self._velocities,
            self.simulation_data.factors,
            self.simulation_data.pressure_rho2_v,
            self.dt,
            self._active_mask,
        )
        iterations_i, residual_f, actual_f = jax.device_get((iterations, residual, actual))
        return int(iterations_i), [float(residual_f)], float(actual_f)

    def _build_iteration_report(self, iterations: int, residual: float, actual_error: float) -> SolverIterationReport:
        return SolverIterationReport(iterations=int(iterations), history=[float(residual)], actual_error=float(actual_error))

    def _record_step_report(
        self,
        *,
        elapsed_s: float,
        dt_used: jax.Array,
        dt_next: jax.Array,
        max_velocity: jax.Array,
        pressure_iter: jax.Array,
        pressure_residual: jax.Array,
        pressure_actual: jax.Array,
        divergence_iter: jax.Array,
        divergence_residual: jax.Array,
        divergence_actual: jax.Array,
        overflow_count: jax.Array,
    ) -> float:
        (
            dt_used_f,
            dt_next_f,
            max_velocity_f,
            pressure_iter_i,
            pressure_residual_f,
            pressure_actual_f,
            divergence_iter_i,
            divergence_residual_f,
            divergence_actual_f,
            overflow_f,
        ) = jax.device_get(
            (
                dt_used,
                dt_next,
                max_velocity,
                pressure_iter,
                pressure_residual,
                pressure_actual,
                divergence_iter,
                divergence_residual,
                divergence_actual,
                overflow_count,
            )
        )
        dt_used_f = float(dt_used_f)
        report = DFSPHStepReport(
            elapsed_s=float(elapsed_s),
            dt_used=dt_used_f,
            dt_next=float(dt_next_f),
            max_velocity=float(max_velocity_f),
            pressure=self._build_iteration_report(int(pressure_iter_i), float(pressure_residual_f), float(pressure_actual_f)),
            divergence=self._build_iteration_report(int(divergence_iter_i), float(divergence_residual_f), float(divergence_actual_f)),
            pressure_eta=self.config.max_density_error_percent * 0.01 * self.config.density0,
            divergence_eta=(self.config.max_divergence_error_percent * 0.01 * self.config.density0) / dt_used_f,
            density0=self.config.density0,
        )
        stats = report.as_stats()
        stats["neighbor_overflow_count"] = float(overflow_f)
        self.last_step_report = report
        self.last_step_stats = stats
        self.last_step_diagnostics = report.as_diagnostics()
        return dt_used_f

    def _refresh_debug_scratch(self) -> None:
        self._find_neighbors()
        active = self._active_mask
        self.simulation_data.density_adv = compute_densities(self._params, self._neighbor_state, active)
        self.simulation_data.factors = compute_factors(self._params, self._neighbor_state)
        self.simulation_data.pressure_accel = compute_pressure_accel(
            self._params,
            self._neighbor_state,
            self.simulation_data.pressure_rho2,
            active,
        )

    def step(self, *, debug: bool = False) -> SimulationState:
        return self.run_steps(1, debug=debug)

    def run_steps(self, steps: int, *, debug: bool = False) -> SimulationState:
        """Advance `steps` DFSPH steps: CompactNSearch feeds the one jitted step, per step."""
        if steps <= 0:
            raise ValueError("steps must be positive")
        self._ensure_compiled()
        last_dt_used = float(jax.device_get(self.dt))
        for _ in range(int(steps)):
            self._refresh_halos()
            fluid_i, fluid_j, valid = self._find_pairs()

            t0 = perf_counter()
            dt_used = self.dt
            (
                self._positions,
                self._velocities,
                self._densities,
                self.simulation_data.pressure_rho2,
                self.simulation_data.pressure_rho2_v,
                dt_next,
                pressure_iter,
                pressure_residual,
                pressure_actual,
                divergence_iter,
                divergence_residual,
                divergence_actual,
                max_velocity,
                overflow_count,
                bender,
            ) = self._step_fn(
                self._params.bender,
                self._positions,
                self._velocities,
                self._densities,
                self.simulation_data.pressure_rho2,
                self.simulation_data.pressure_rho2_v,
                self.dt,
                self._active_mask,
                fluid_i,
                fluid_j,
                valid,
            )
            self._positions.block_until_ready()
            elapsed = perf_counter() - t0

            dt_next = allreduce_min(self.mpi, dt_next)
            self.dt = dt_next
            self._params = self._params.with_bender(bender)
            self._migrate_owners()
            self._neighbor_state = None
            self._step_index += 1
            last_dt_used = self._record_step_report(
                elapsed_s=elapsed,
                dt_used=dt_used,
                dt_next=dt_next,
                max_velocity=max_velocity,
                pressure_iter=pressure_iter,
                pressure_residual=pressure_residual,
                pressure_actual=pressure_actual,
                divergence_iter=divergence_iter,
                divergence_residual=divergence_residual,
                divergence_actual=divergence_actual,
                overflow_count=overflow_count,
            )
            if (not self.distributed) and self.config.steps_per_z_sort > 0 and self._step_index % self.config.steps_per_z_sort == 0:
                self._apply_zsort()

        if debug:
            self._refresh_debug_scratch()

        return self._snapshot_state(last_dt_used, step=steps)

    def _apply_zsort(self) -> None:
        order = self._zsort_fn(self._positions)
        self._positions = jnp.take(self._positions, order, axis=0)
        self._velocities = jnp.take(self._velocities, order, axis=0)
        self._densities = jnp.take(self._densities, order, axis=0)
        self._active_mask = jnp.take(self._active_mask, order, axis=0)
        self.simulation_data.reorder(order)
        self._neighbor_state = None

    def _snapshot_state(self, dt_used: float, step: int = 1) -> SimulationState:
        return SimulationState(
            positions=self.positions,
            velocities=self.velocities,
            densities=self.densities,
            time=dt_used,
            step=step,
        )

    def run(self, steps: int, save_every: int = 0, log_every: int = 0) -> list[SimulationState]:
        states: list[SimulationState] = []
        sim_time = 0.0
        for step in range(1, steps + 1):
            state = self.step()
            report = self.last_step_report
            sim_time += report.dt_used if report is not None else float(state.time)
            state.time = sim_time
            state.step = step
            if report is not None and log_every > 0 and (step % log_every == 0):
                print(report.format_log_line(step, steps, sim_time), flush=True)
            if save_every and step % save_every == 0:
                states.append(state)
        return states
