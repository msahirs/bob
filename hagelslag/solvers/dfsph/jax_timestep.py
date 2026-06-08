from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import jax
import jax.numpy as jnp

from ...boundaries.factory import create_boundary_model
from ...boundaries.bender2019 import Bender2019BoundarySet, Bender2019RuntimeData
from ...boundaries.jax_interface import BoundaryParticleData, prepare_boundary_pairs
from ...geometry.fluid_block import make_fluid_block
from ...runtime.config import DamBreakConfig
from ...runtime.jax_execution import JaxExecution, configure_compilation_cache
from ...runtime.state import SimulationState
from ...search.jax_neighbors import build_fluid_neighbors, create_neighbor_search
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
from .step import make_precompute_function, make_step_function, make_steps_function


class DFSPH:
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        self.dtype = jnp.asarray(self.config.dt).dtype
        configure_compilation_cache(
            self.config.jax_compilation_cache_dir,
            self.config.jax_persistent_cache_min_compile_time_secs,
        )
        self.execution = JaxExecution.create(self.config.jax_device_count)
        initial_positions = jnp.asarray(make_fluid_block(self.config), dtype=self.dtype)
        self.active_particle_count = int(initial_positions.shape[0])
        self.particle_capacity = self._round_up_to_multiple(self.active_particle_count, max(int(self.execution.mesh.size), 1))
        self._positions = self.execution.put_particles(self._pad_particle_array(initial_positions, fill_value=0.0, repeat_last=True))
        self._velocities = self.execution.put_particles(self._pad_particle_array(jnp.zeros_like(initial_positions), fill_value=0.0))
        self._densities = self.execution.put_particles(
            self._pad_particle_array(
                jnp.full(self.active_particle_count, self.config.density0, dtype=self.dtype),
                fill_value=self.config.density0,
            )
        )
        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.active_particle_count)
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
        directed_neighbors_per_particle = int(self.config.neighbor_max_pairs_per_particle)
        tentative_max_fluid_pairs = max(
            1,
            self.active_particle_count * directed_neighbors_per_particle,
        )
        _, pair_probe = build_fluid_neighbors(
            self.neighbor_search,
            self._positions,
            tentative_max_fluid_pairs,
            self.active_particle_count,
        )
        probe_valid_count, probe_overflow = jax.device_get(
            (
                jnp.sum(pair_probe.valid.astype(jnp.int32)),
                pair_probe.overflow_count,
            )
        )
        probed_pairs = max(1, int(probe_valid_count) + int(probe_overflow))
        if int(probe_overflow) == 0:
            safety_margin = max(8192, probed_pairs // 64)
            max_fluid_pairs = probed_pairs + safety_margin
        else:
            safety_margin = max(8192, tentative_max_fluid_pairs // 16, probed_pairs // 16)
            max_fluid_pairs = max(tentative_max_fluid_pairs, probed_pairs) + safety_margin
        max_fluid_pairs = self._round_up_to_multiple(max_fluid_pairs, max(int(self.execution.mesh.size), 1))
        max_boundary_pairs = (
            self._probe_bender_boundary_capacity(bender)
            if use_bender
            else max(1, self.active_particle_count * int(self.config.boundary_max_pairs_per_particle))
        )
        max_boundary_pairs = self._round_up_to_multiple(max_boundary_pairs, max(int(self.execution.mesh.size), 1))
        support_radius = self.config.support_radius
        if support_radius is None:
            raise RuntimeError("support_radius must be initialized in DamBreakConfig")
        gravity = self.config.gravity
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
        self._step_fn = make_step_function(self._params)
        self._steps_fn = make_steps_function(self._params)
        self._precompute_fn = make_precompute_function(self._params)
        self._zsort_fn = jax.jit(lambda positions: compute_zsort_order_masked(self.grid, positions, self.active_particle_count))
        self._neighbor_state: NeighborState | None = None
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}
        self._step_index = 0
        self._apply_zsort()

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

    def _probe_bender_boundary_capacity(self, bender: Bender2019RuntimeData | Bender2019BoundarySet | None) -> int:
        if bender is None:
            return 1
        full_capacity = max(1, self.active_particle_count * self._bender_body_count(bender))
        boundary = prepare_boundary_pairs(
            particle_count=self.particle_capacity,
            active_particle_count=self.active_particle_count,
            grid=self.grid,
            bender=bender,
            boundary_particles=self._params.boundary_particles if hasattr(self, "_params") else BoundaryParticleData(
                positions=self.boundary_positions,
                volumes=self.boundary_volumes,
                table=None,
                has_particles=False,
            ),
            particle_cell_ids=jnp.zeros(self.particle_capacity, dtype=jnp.int32),
            positions=self._positions,
            support_radius=float(self.config.support_radius),
            max_boundary_pairs=full_capacity,
        )
        valid_count, overflow_count = jax.device_get(
            (
                jnp.sum(boundary[2].astype(jnp.int32)),
                boundary[6],
            )
        )
        used = max(1, int(valid_count) + int(overflow_count))
        margin = max(8192, used // 4)
        return min(full_capacity, used + margin)

    def _set_bender_runtime(self, bender: Bender2019RuntimeData | Bender2019BoundarySet | None) -> None:
        max_boundary_pairs = self._params.max_boundary_pairs
        if self._params.use_bender_boundary:
            current_body_count = self._bender_body_count(self._params.bender)
            next_body_count = self._bender_body_count(bender)
            if next_body_count != current_body_count:
                max_boundary_pairs = self._probe_bender_boundary_capacity(bender)
            max_boundary_pairs = self._round_up_to_multiple(max_boundary_pairs, max(int(self.execution.mesh.size), 1))
        rebuild_step = max_boundary_pairs != self._params.max_boundary_pairs
        self._params = replace(self._params.with_bender(bender), max_boundary_pairs=max_boundary_pairs)
        self._precompute_fn = make_precompute_function(self._params)
        if rebuild_step:
            self._step_fn = make_step_function(self._params)
            self._steps_fn = make_steps_function(self._params)
        if bender is not None:
            self.boundary_model.rigid_body = bender.rigid_body

    def _find_neighbors(self) -> None:
        self._neighbor_state = self._precompute_fn(self._positions)

    def _require_neighbors(self) -> NeighborState:
        if self._neighbor_state is None:
            self._neighbor_state = self._precompute_fn(self._positions)
        return self._neighbor_state

    def compute_densities(self) -> jax.Array:
        return self._trim_particles(compute_densities(self._params, self._require_neighbors()))

    def compute_factors(self) -> jax.Array:
        return self._trim_particles(compute_factors(self._params, self._require_neighbors()))

    def compute_density_change(self, velocities: jax.Array) -> jax.Array:
        padded_velocities = self._pad_particle_array(jnp.asarray(velocities, dtype=self.dtype), fill_value=0.0)
        active = self._params.particle_active_mask()
        return self._trim_particles(compute_density_change(self._params, self._require_neighbors(), padded_velocities, active))

    def compute_pressure_accel(self, pressure_rho2: jax.Array) -> jax.Array:
        padded_pressure = self._pad_particle_array(jnp.asarray(pressure_rho2, dtype=self.dtype), fill_value=0.0)
        active = self._params.particle_active_mask()
        return self._trim_particles(compute_pressure_accel(self._params, self._require_neighbors(), padded_pressure, active))

    def compute_aij_pj(self, accel: jax.Array) -> jax.Array:
        padded_accel = self._pad_particle_array(jnp.asarray(accel, dtype=self.dtype), fill_value=0.0)
        return self._trim_particles(compute_aij_pj(self._params, self._require_neighbors(), padded_accel))

    def compute_pressure_accel_and_aij_pj(self, pressure_rho2: jax.Array) -> tuple[jax.Array, jax.Array]:
        padded_pressure = self._pad_particle_array(jnp.asarray(pressure_rho2, dtype=self.dtype), fill_value=0.0)
        active = self._params.particle_active_mask()
        accel, aij = compute_pressure_accel_and_aij(self._params, self._require_neighbors(), padded_pressure, active)
        return self._trim_particles(accel), self._trim_particles(aij)

    def _divergence_solve(self) -> tuple[int, list[float], float]:
        self._velocities, self.simulation_data.pressure_accel, _pressure, self.simulation_data.pressure_rho2_v, iterations, residual, actual = divergence_solve(
            self._params,
            self._require_neighbors(),
            self._velocities,
            self.simulation_data.factors,
            self.simulation_data.pressure_rho2_v,
            self.dt,
            self._params.particle_active_mask(),
        )
        iterations_i, residual_f, actual_f = jax.device_get((iterations, residual, actual))
        return int(iterations_i), [float(residual_f)], float(actual_f)

    def _pressure_solve(self) -> tuple[int, list[float], float]:
        (
            self._velocities,
            self.simulation_data.pressure_accel,
            _pressure,
            self.simulation_data.pressure_rho2,
            self.simulation_data.density_adv,
            iterations,
            residual,
            actual,
        ) = pressure_solve(
            self._params,
            self._require_neighbors(),
            self._densities,
            self._velocities,
            self.simulation_data.factors,
            self.simulation_data.pressure_rho2,
            self.dt,
            self._params.particle_active_mask(),
        )
        iterations_i, residual_f, actual_f = jax.device_get((iterations, residual, actual))
        return int(iterations_i), [float(residual_f)], float(actual_f)

    def _build_iteration_report(self, iterations: int, residual: float, actual_error: float) -> SolverIterationReport:
        return SolverIterationReport(iterations=int(iterations), history=[float(residual)], actual_error=float(actual_error))

    def step(self) -> SimulationState:
        t0 = perf_counter()
        dt_used = self.dt
        result = self._step_fn(
            self._params.bender,
            self._positions,
            self._velocities,
            self._densities,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self.dt,
        )
        result[0].block_until_ready()
        elapsed = perf_counter() - t0
        (
            positions,
            velocities,
            densities,
            pressure_rho2,
            pressure_rho2_v,
            density_adv,
            factors,
            pressure_accel,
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
        ) = result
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
        self._positions = positions
        self._velocities = velocities
        self._densities = densities
        self.simulation_data.pressure_rho2 = pressure_rho2
        self.simulation_data.pressure_rho2_v = pressure_rho2_v
        self.simulation_data.density_adv = density_adv
        self.simulation_data.factors = factors
        self.simulation_data.pressure_accel = pressure_accel
        self.dt = dt_next
        self._set_bender_runtime(bender)
        self._neighbor_state = None
        self._step_index += 1
        if self.config.steps_per_z_sort > 0 and self._step_index % self.config.steps_per_z_sort == 0:
            self._apply_zsort()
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

    def run_steps(self, steps: int) -> SimulationState:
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
            result = self._steps_fn(
                self._params.bender,
                self._positions,
                self._velocities,
                self._densities,
                self.simulation_data.pressure_rho2,
                self.simulation_data.pressure_rho2_v,
                self.dt,
                chunk,
            )
            result[0].block_until_ready()
            elapsed = perf_counter() - t0
            (
                positions,
                velocities,
                densities,
                pressure_rho2,
                pressure_rho2_v,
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
            ) = result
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
            self._positions = positions
            self._velocities = velocities
            self._densities = densities
            self.simulation_data.pressure_rho2 = pressure_rho2
            self.simulation_data.pressure_rho2_v = pressure_rho2_v
            self.dt = dt_next
            self._set_bender_runtime(bender)
            self._neighbor_state = None
            self._step_index += chunk
            remaining -= chunk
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
        order = self._zsort_fn(self._positions)
        self._positions = jnp.take(self._positions, order, axis=0)
        self._velocities = jnp.take(self._velocities, order, axis=0)
        self._densities = jnp.take(self._densities, order, axis=0)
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
