from __future__ import annotations

from dataclasses import replace
from math import ceil
from time import perf_counter

import jax
import jax.numpy as jnp

from ...boundaries.factory import create_boundary_model
from ...boundaries.bender2019 import Bender2019RuntimeData
from ...geometry.fluid_block import make_fluid_block
from ...runtime.config import DamBreakConfig
from ...runtime.jax_execution import JaxExecution
from ...runtime.state import SimulationState
from ...search.jax_neighbors import create_neighbor_search
from ...search.jax_utils import build_cell_table, compute_zsort_order, lattice_cell_capacity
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
from .params import BoundaryParticleData, DFSPHParameters
from .neighbors import NeighborState
from .report import DFSPHStepReport, SolverIterationReport
from .simulation_data import DFSPHSimulationData
from .step import make_compiled_steps_function, make_precompute_function, make_step_function


def _lattice_neighbor_count(support_to_spacing: float) -> int:
    radius = float(support_to_spacing)
    radius2 = radius * radius
    limit = int(ceil(radius))
    count = 0
    eps = 1.0e-7
    for dz in range(-limit, limit + 1):
        for dy in range(-limit, limit + 1):
            for dx in range(-limit, limit + 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if float(dx * dx + dy * dy + dz * dz) <= radius2 + eps:
                    count += 1
    return count


class DFSPH:
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        self.dtype = jnp.float32
        self.execution = JaxExecution.create(self.config.jax_device_count)
        self.positions = self.execution.put_particles(jnp.asarray(make_fluid_block(self.config), dtype=self.dtype))
        self.velocities = self.execution.put_particles(jnp.zeros_like(self.positions))
        self.densities = self.execution.put_particles(jnp.full(self.positions.shape[0], self.config.density0, dtype=self.dtype))
        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.positions.shape[0])
        self.boundary_positions = self.execution.put_particles(jnp.asarray(self.boundary_model.sample_positions, dtype=self.dtype))
        self.boundary_volumes = self.execution.put_particles(jnp.asarray(self.boundary_model.sample_volumes, dtype=self.dtype))
        self.neighbor_search = create_neighbor_search(self.config)
        self.grid = self.neighbor_search.grid

        use_bender = str(self.config.boundary_method).lower() == "bender2019"
        bender = Bender2019RuntimeData.from_boundary_model(self.boundary_model, self.dtype) if use_bender else None
        boundary_max_particles_per_cell = lattice_cell_capacity(
            self.grid.cell_size,
            self.config.boundary_spacing,
            self.config.boundary_max_particles_per_cell,
        )
        boundary_table = (
            None
            if use_bender or self.boundary_positions.shape[0] == 0
            else build_cell_table(self.grid, self.boundary_positions, boundary_max_particles_per_cell)
        )
        support_to_spacing = self.config.support_radius / self.config.spacing
        lattice_neighbor_estimate = _lattice_neighbor_count(support_to_spacing)
        directed_neighbors_per_particle = max(
            int(self.config.neighbor_max_pairs_per_particle),
            lattice_neighbor_estimate,
        )
        self._params = DFSPHParameters(
            neighbor_search=self.neighbor_search,
            bender=bender,
            boundary_particles=BoundaryParticleData(
                positions=self.boundary_positions,
                volumes=self.boundary_volumes,
                table=boundary_table,
                has_particles=not use_bender and self.boundary_positions.shape[0] > 0,
            ),
            particle_count=int(self.positions.shape[0]),
            dtype=self.dtype,
            density0=float(self.config.density0),
            fluid_volume=float(self.config.fluid_volume),
            particle_mass=float(self.config.particle_mass),
            support_radius=float(self.config.support_radius),
            particle_diameter=float(self.config.particle_diameter),
            particle_radius=float(self.config.particle_radius),
            viscosity=float(self.config.viscosity),
            boundary_viscosity=float(self.config.boundary_viscosity),
            gravity=tuple(float(v) for v in self.config.gravity),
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
            max_fluid_pairs=max(1, (int(self.positions.shape[0]) * directed_neighbors_per_particle + 1) // 2),
            max_boundary_pairs=max(1, int(self.positions.shape[0]) * int(self.config.boundary_max_pairs_per_particle)),
        )
        self.dt = jnp.asarray(self.config.dt, dtype=self.dtype)
        self.simulation_data = DFSPHSimulationData.allocate(self.positions.shape[0], self.dtype)
        self.simulation_data = DFSPHSimulationData(
            density_adv=self.execution.put_particles(self.simulation_data.density_adv),
            factors=self.execution.put_particles(self.simulation_data.factors),
            pressure_accel=self.execution.put_particles(self.simulation_data.pressure_accel),
            pressure_rho2=self.execution.put_particles(self.simulation_data.pressure_rho2),
            pressure_rho2_v=self.execution.put_particles(self.simulation_data.pressure_rho2_v),
        )
        self._step_fn = make_step_function(self._params)
        self._compiled_steps_fn = make_compiled_steps_function(self._params)
        self._precompute_fn = make_precompute_function(self._params)
        self._zsort_fn = jax.jit(lambda positions: compute_zsort_order(self.grid, positions))
        self._neighbor_state: NeighborState | None = None
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}
        self._step_index = 0
        self._apply_zsort()

    def _find_neighbors(self) -> None:
        self._neighbor_state = self._precompute_fn(self.positions)

    def _require_neighbors(self) -> NeighborState:
        if self._neighbor_state is None:
            self._neighbor_state = self._precompute_fn(self.positions)
        return self._neighbor_state

    def compute_densities(self) -> jax.Array:
        return compute_densities(self._params, self._require_neighbors())

    def compute_factors(self) -> jax.Array:
        return compute_factors(self._params, self._require_neighbors())

    def compute_density_change(self, velocities: jax.Array) -> jax.Array:
        return compute_density_change(self._params, self._require_neighbors(), jnp.asarray(velocities, dtype=self.dtype))

    def compute_pressure_accel(self, pressure_rho2: jax.Array) -> jax.Array:
        return compute_pressure_accel(self._params, self._require_neighbors(), jnp.asarray(pressure_rho2, dtype=self.dtype))

    def compute_aij_pj(self, accel: jax.Array) -> jax.Array:
        return compute_aij_pj(self._params, self._require_neighbors(), jnp.asarray(accel, dtype=self.dtype))

    def compute_pressure_accel_and_aij_pj(self, pressure_rho2: jax.Array) -> tuple[jax.Array, jax.Array]:
        return compute_pressure_accel_and_aij(self._params, self._require_neighbors(), jnp.asarray(pressure_rho2, dtype=self.dtype))

    def _divergence_solve(self) -> tuple[int, list[float], float]:
        self.velocities, self.simulation_data.pressure_accel, self.simulation_data.pressure_rho2_v, iterations, residual, actual = divergence_solve(
            self._params,
            self._require_neighbors(),
            self.velocities,
            self.simulation_data.factors,
            self.simulation_data.pressure_rho2_v,
            self.dt,
        )
        iterations_i, residual_f, actual_f = jax.device_get((iterations, residual, actual))
        return int(iterations_i), [float(residual_f)], float(actual_f)

    def _pressure_solve(self) -> tuple[int, list[float], float]:
        (
            self.velocities,
            self.simulation_data.pressure_accel,
            self.simulation_data.pressure_rho2,
            self.simulation_data.density_adv,
            iterations,
            residual,
            actual,
        ) = pressure_solve(
            self._params,
            self._require_neighbors(),
            self.densities,
            self.velocities,
            self.simulation_data.factors,
            self.simulation_data.pressure_rho2,
            self.dt,
        )
        iterations_i, residual_f, actual_f = jax.device_get((iterations, residual, actual))
        return int(iterations_i), [float(residual_f)], float(actual_f)

    def _build_iteration_report(self, iterations: int, residual: float, actual_error: float) -> SolverIterationReport:
        return SolverIterationReport(iterations=int(iterations), history=[float(residual)], actual_error=float(actual_error))

    def step(self) -> SimulationState:
        t0 = perf_counter()
        dt_used = self.dt
        (
            self.positions,
            self.velocities,
            self.densities,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self.simulation_data.density_adv,
            self.simulation_data.factors,
            self.simulation_data.pressure_accel,
            self.dt,
            pressure_iter,
            pressure_residual,
            pressure_actual,
            divergence_iter,
            divergence_residual,
            divergence_actual,
            max_velocity,
            overflow_count,
            _,
        ) = self._step_fn(
            self.positions,
            self.velocities,
            self.densities,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self.dt,
        )
        self.positions.block_until_ready()
        self._neighbor_state = None
        self._step_index += 1
        if self.config.steps_per_z_sort > 0 and self._step_index % self.config.steps_per_z_sort == 0:
            self._apply_zsort()
        elapsed = perf_counter() - t0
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
                self.dt,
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
            elapsed_s=elapsed,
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
        return self._snapshot_state(dt_used_f)

    def run_compiled_steps(self, steps: int) -> SimulationState:
        if steps <= 0:
            raise ValueError("steps must be positive")
        remaining = int(steps)
        last_dt_used = float(jax.device_get(self.dt))
        while remaining > 0:
            if self.config.steps_per_z_sort > 0:
                steps_until_sort = self.config.steps_per_z_sort - (self._step_index % self.config.steps_per_z_sort)
                chunk = min(remaining, steps_until_sort)
            else:
                chunk = remaining

            t0 = perf_counter()
            dt_used = self.dt
            (
                self.positions,
                self.velocities,
                self.densities,
                self.simulation_data.pressure_rho2,
                self.simulation_data.pressure_rho2_v,
                self.simulation_data.density_adv,
                self.simulation_data.factors,
                self.simulation_data.pressure_accel,
                self.dt,
                pressure_iter,
                pressure_residual,
                pressure_actual,
                divergence_iter,
                divergence_residual,
                divergence_actual,
                max_velocity,
                overflow_count,
                _,
            ) = self._compiled_steps_fn(
                self.positions,
                self.velocities,
                self.densities,
                self.simulation_data.pressure_rho2,
                self.simulation_data.pressure_rho2_v,
                self.dt,
                chunk,
            )
            self.positions.block_until_ready()
            elapsed = perf_counter() - t0
            self._neighbor_state = None
            self._step_index += chunk
            remaining -= chunk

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
                    self.dt,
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
            last_dt_used = float(dt_used_f)
            report = DFSPHStepReport(
                elapsed_s=elapsed / float(chunk),
                dt_used=last_dt_used,
                dt_next=float(dt_next_f),
                max_velocity=float(max_velocity_f),
                pressure=self._build_iteration_report(int(pressure_iter_i), float(pressure_residual_f), float(pressure_actual_f)),
                divergence=self._build_iteration_report(int(divergence_iter_i), float(divergence_residual_f), float(divergence_actual_f)),
                pressure_eta=self.config.max_density_error_percent * 0.01 * self.config.density0,
                divergence_eta=(self.config.max_divergence_error_percent * 0.01 * self.config.density0) / last_dt_used,
                density0=self.config.density0,
            )
            stats = report.as_stats()
            stats["neighbor_overflow_count"] = float(overflow_f)
            self.last_step_report = report
            self.last_step_stats = stats
            self.last_step_diagnostics = report.as_diagnostics()

            if self.config.steps_per_z_sort > 0 and self._step_index % self.config.steps_per_z_sort == 0:
                self._apply_zsort()

        return self._snapshot_state(last_dt_used, step=steps)

    def _apply_zsort(self) -> None:
        order = self._zsort_fn(self.positions)
        self.positions = jnp.take(self.positions, order, axis=0)
        self.velocities = jnp.take(self.velocities, order, axis=0)
        self.densities = jnp.take(self.densities, order, axis=0)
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
