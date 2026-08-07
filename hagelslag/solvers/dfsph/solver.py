from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from time import perf_counter
import weakref

from ...runtime.jax_flags import configure_jax_runtime_env

configure_jax_runtime_env()

import jax
import jax.numpy as jnp

from ...boundaries.registry import create_boundary_model
from ...boundaries.boundary_model_bender2019 import (
    Bender2019RuntimeData,
    bender_bodies,
    build_bender_boundary_set,
)
from ...boundaries.rigid_body import integrate_kinematics_batch, stack_kinematics
from ...boundaries.rigid_contact_body import build_rigid_contact_bodies
from ...boundaries.rigid_contact_constraints import build_rigid_contact_plan
from ...boundaries.rigid_contact_ffi import solve_native_rigid_contacts
from ...forces.viscosity import create_viscosity
from ...search.compact_nsearch import register_ffi_targets, release_search_cache, target_name
from ...geometry.fluid_block import make_fluid_block
from ...runtime.config import DamBreakConfig
from ...runtime.jax_execution import JaxExecution, configure_compilation_cache
from ...runtime.state import SimulationState
from ...search.neighbors import create_neighbor_search
from .params import DFSPHParameters
from ...boundaries.boundary_step import build_bender_boundary_map_plan
from ..sph.ffi import DIAGNOSTIC_SIZE
from .time_step import create_compiled_density_evaluation, create_compiled_time_step
from .report import DFSPHStepReport, SolverIterationReport
from .simulation_data import DFSPHSimulationData

_MAX_COMPILED_SCAN_PROGRAMS = 4


@dataclass(frozen=True, slots=True)
class NativeNeighborInspection:
    boundary_kernel_weighted_sum: jax.Array
    total_neighbor_counts: jax.Array
    overflow_count: jax.Array


class DFSPH:
    def __init__(self, config: DamBreakConfig):
        self.config = replace(config)
        configure_compilation_cache(
            self.config.jax_compilation_cache_dir,
            self.config.jax_persistent_cache_min_compile_time_secs,
        )
        self.execution = JaxExecution.create()
        self.dtype = jnp.asarray(0.0).dtype
        initial_positions = jnp.asarray(make_fluid_block(self.config), dtype=self.dtype)
        self.global_active_particle_count = int(initial_positions.shape[0])
        self.active_particle_count = self.global_active_particle_count
        self.particle_capacity = self.global_active_particle_count

        capacity = self.particle_capacity
        self._active_mask = self.execution.put_particles(jnp.ones(capacity, dtype=jnp.bool_))
        self._positions = self.execution.put_particles(initial_positions)
        self._velocities = self.execution.put_particles(jnp.zeros((capacity, 3), dtype=self.dtype))
        self._densities = self.execution.put_particles(
            jnp.full((capacity,), float(self.config.density0), dtype=self.dtype)
        )
        self._factor_workspace = self.execution.put_particles(
            jnp.zeros((capacity,), dtype=self.dtype)
        )
        self._volumes = self.execution.put_particles(
            jnp.full((capacity,), float(self.config.fluid_volume), dtype=self.dtype)
        )

        # Selected non-pressure force models (pluggable, mirrors SPlisHSPlasH).
        self._viscosity = create_viscosity(self.config.viscosity_method)

        self.boundary_model = create_boundary_model(self.config)
        self.boundary_model.initialize_fluid_state(self.particle_capacity)
        if str(self.config.boundary_method).lower() == "bender2019":
            self._bender_data = build_bender_boundary_set(self.config, self.boundary_model, self.dtype)
        else:
            self._bender_data = None
        # Rigid-body contact plan: the same native generator+solver the
        # rigid-only stepper uses. Built once from the scene's container +
        # rigid bodies; empty when there are no dynamic bodies.
        if self.config.rigid_bodies:
            contact_bodies = build_rigid_contact_bodies(self.config, self.dtype)
            self._contact_plan = build_rigid_contact_plan(
                contact_bodies,
                (None, *(d.geometry for d in self.config.rigid_bodies)),
                self.dtype,
            )
        else:
            self._contact_plan = None
        # Static Bender volume-map buffers, concatenated once so the jitted step
        # re-materializes no map data per step (only body kinematics vary).
        if self._bender_data is not None:
            self._boundary_plan = build_bender_boundary_map_plan(
                bender_bodies(self._bender_data), self.dtype
            )
        else:
            self._boundary_plan = None
        if self._bender_data is None:
            boundary_positions = jnp.asarray(self.boundary_model.sample_positions, dtype=self.dtype)
            boundary_volumes = jnp.asarray(self.boundary_model.sample_volumes, dtype=self.dtype)
        else:
            boundary_positions = jnp.zeros((capacity, 3), dtype=self.dtype)
            boundary_volumes = jnp.zeros((capacity,), dtype=self.dtype)
        self.boundary_positions = self.execution.put_particles(boundary_positions)
        self.boundary_volumes = self.execution.put_particles(boundary_volumes)
        self.neighbor_search = create_neighbor_search(self.config)

        support_radius = self.config.support_radius
        if support_radius is None:
            raise RuntimeError("support_radius must be initialized in DamBreakConfig")
        gravity = self.config.gravity
        self._params = DFSPHParameters(
            neighbor_search=self.neighbor_search,
            bender=self._bender_data,
            particle_count=self.particle_capacity,
            dtype=self.dtype,
            density0=float(self.config.density0),
            fluid_volume=float(self.config.fluid_volume),
            support_radius=float(support_radius),
            particle_diameter=float(self.config.particle_diameter),
            particle_radius=float(self.config.particle_radius),
            viscosity=float(self.config.viscosity),
            boundary_viscosity=float(self.config.boundary_viscosity),
            viscosity_method=int(self._viscosity.method_id),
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
            use_bender_boundary=self._bender_data is not None,
            sim2d=bool(self.config.sim2d),
            active_particle_count=self.active_particle_count,
        )
        self.dt = jnp.asarray(float(self.config.dt), dtype=self.dtype)
        self.simulation_data = DFSPHSimulationData.allocate(self.particle_capacity, self.dtype)
        self.simulation_data = DFSPHSimulationData(
            pressure_rho2=self.execution.put_particles(self.simulation_data.pressure_rho2),
            pressure_rho2_v=self.execution.put_particles(self.simulation_data.pressure_rho2_v),
        )
        self._step_fn = create_compiled_time_step(
            self._params,
            contact_plan=self._contact_plan,
            boundary_plan=self._boundary_plan,
            sort_interval=int(self.config.steps_per_z_sort),
        )
        self._density_fn = create_compiled_density_evaluation(
            self._params, boundary_plan=self._boundary_plan
        )
        # A scan length is static in XLA. Keep a small LRU instead of retaining
        # one compiled executable for every arbitrary run length.
        self._scan_cache: OrderedDict[int, object] = OrderedDict()
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}
        self._native_diagnostics = jnp.zeros((DIAGNOSTIC_SIZE,), dtype=self.dtype)
        self._step_index = jnp.asarray(0, dtype=jnp.int32)
        self._last_factors: jax.Array | None = None
        self._init_body_kinematics()
        # The carried density must describe the seeded state.  Starting with a
        # placeholder rho0 hid under-supported free-surface particles until the
        # first solve, making the public initial state physically inconsistent.
        # This is the same density/factor pass used at the beginning of every
        # SPlisHSPlasH time step, run once after the boundary state exists.
        self._neighbor_inspection = self._find_neighbors()
        self._closed = False
        self._cache_finalizer = weakref.finalize(
            self, release_search_cache, self.dtype, self.neighbor_search.cache_id
        )

    def close(self) -> None:
        """Release native search/neighbor-row memory owned by this solver."""
        if self._closed:
            return
        self._scan_cache.clear()
        self._cache_finalizer()
        self._closed = True

    def __enter__(self) -> "DFSPH":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _init_body_kinematics(self) -> None:
        """Initializes the per-body rigid kinematics carry arrays [B, .]."""
        bodies = self._bender_bodies()
        if bodies:
            (
                self._body_positions,
                self._body_rotations,
                self._body_velocities,
                self._body_angular_velocities,
            ) = stack_kinematics(tuple(b.rigid_body for b in bodies), self.dtype)
        else:
            # No Bender boundary (e.g. Akinci path): a single placeholder body so
            # the step signature stays uniform; the native path ignores it.
            self._body_positions = jnp.zeros((1, 3), dtype=self.dtype)
            self._body_rotations = jnp.broadcast_to(jnp.eye(3, dtype=self.dtype), (1, 3, 3))
            self._body_velocities = jnp.zeros((1, 3), dtype=self.dtype)
            self._body_angular_velocities = jnp.zeros((1, 3), dtype=self.dtype)

    def _bender_bodies(self) -> tuple[Bender2019RuntimeData, ...]:
        return bender_bodies(self._bender_data)

    @property
    def rigid_body_positions(self) -> jax.Array:
        """Current world positions of all Bender bodies [B, 3] (container first)."""
        return self._body_positions

    def _trim_particles(self, values: jax.Array) -> jax.Array:
        return values[: self.active_particle_count]

    def _pad_particle_array(self, values: jax.Array, *, fill_value: float, repeat_last: bool = False) -> jax.Array:
        values = jnp.asarray(values, dtype=self.dtype)
        missing = self.particle_capacity - int(values.shape[0])
        if missing <= 0:
            return values
        pad_shape = (missing,) + tuple(values.shape[1:])
        if repeat_last and values.ndim > 1 and int(values.shape[0]) > 0:
            padding = jnp.broadcast_to(values[-1], pad_shape)
        else:
            padding = jnp.full(pad_shape, fill_value, dtype=values.dtype)
        return jnp.concatenate((values, padding), axis=0)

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

    @property
    def pressure(self) -> jax.Array:
        """Per-particle physical pressure (Pa) from the constant-density solve.

        The solver's carried state (simulation_data.pressure_rho2) is DFSPH's
        internal p/rho^2 variable -- SPlisHSPlasH exports this same quantity
        unconverted (labeled "p / rho^2"), since it never needs raw Pa
        internally. Multiplying by rho^2 recovers actual pressure.
        """
        pressure_rho2 = self._trim_particles(self.simulation_data.pressure_rho2)
        densities = self.densities
        return pressure_rho2 * densities * densities

    def compute_densities(self) -> jax.Array:
        return self.densities

    def compute_factors(self) -> jax.Array:
        if self._last_factors is None:
            self._find_neighbors()
        return self._trim_particles(self._last_factors)

    def _find_neighbors(self) -> NativeNeighborInspection:
        densities, factors, neighbor_counts, boundary_sum, diagnostics = self._density_fn(
            self._positions,
            self._velocities,
            self._volumes,
            self._active_mask,
            self.boundary_positions,
            self.boundary_volumes,
            self._body_positions,
            self._body_rotations,
            self._body_velocities,
            self._body_angular_velocities,
            self._densities,
            self._factor_workspace,
        )
        self._densities = self.execution.put_particles(densities)
        self._factor_workspace = self.execution.put_particles(factors)
        self._last_factors = self.execution.put_particles(factors)
        self._native_diagnostics = diagnostics
        self._neighbor_inspection = NativeNeighborInspection(
            boundary_kernel_weighted_sum=self._trim_particles(boundary_sum),
            total_neighbor_counts=self._trim_particles(neighbor_counts),
            overflow_count=jnp.asarray(0, dtype=self.dtype),
        )
        return self._neighbor_inspection

    def _carry(self) -> tuple[jax.Array, ...]:
        return (
            self._positions,
            self._velocities,
            self._densities,
            self._volumes,
            self._active_mask,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self._factor_workspace,
            self.dt,
            self._step_index,
            self._native_diagnostics,
            self._body_positions,
            self._body_rotations,
            self._body_velocities,
            self._body_angular_velocities,
        )

    def _store_carry(self, carry: tuple[jax.Array, ...]) -> None:
        (
            self._positions,
            self._velocities,
            self._densities,
            self._volumes,
            self._active_mask,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self._factor_workspace,
            self.dt,
            self._step_index,
            self._native_diagnostics,
            self._body_positions,
            self._body_rotations,
            self._body_velocities,
            self._body_angular_velocities,
        ) = carry
        self._last_factors = None

    def _single_step(self, carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return self._step_fn(
            carry[0],
            carry[1],
            carry[2],
            carry[3],
            carry[4],
            carry[5],
            carry[6],
            carry[7],
            carry[8],
            carry[9],
            self.boundary_positions,
            self.boundary_volumes,
            carry[11],
            carry[12],
            carry[13],
            carry[14],
        )

    def _scan_fn(self, steps: int):
        steps = int(steps)
        fn = self._scan_cache.pop(steps, None)
        if fn is not None:
            self._scan_cache[steps] = fn
            return fn

        def run(carry):
            def body(current, _):
                return self._single_step(current), None

            final, _ = jax.lax.scan(body, carry, xs=None, length=steps)
            return final

        fn = jax.jit(run, donate_argnums=(0,))
        if len(self._scan_cache) >= _MAX_COMPILED_SCAN_PROGRAMS:
            self._scan_cache.popitem(last=False)
        self._scan_cache[steps] = fn
        return fn

    def _record_step_report(self, elapsed_s: float, dt_used: float, steps: int) -> None:
        diagnostics, dt_next = jax.device_get((self._native_diagnostics, self.dt))
        dt_used_f = float(dt_used)
        dt_next_f = float(dt_next)
        pressure_iter = int(diagnostics[8])
        pressure_residual = float(diagnostics[9])
        divergence_iter = int(diagnostics[4])
        divergence_residual = float(diagnostics[5])
        max_velocity = float(diagnostics[13])
        report = DFSPHStepReport(
            elapsed_s=float(elapsed_s),
            dt_used=dt_used_f,
            dt_next=dt_next_f,
            max_velocity=max_velocity,
            pressure=SolverIterationReport(
                iterations=pressure_iter,
                history=[pressure_residual],
                actual_error=pressure_residual,
            ),
            divergence=SolverIterationReport(
                iterations=divergence_iter,
                history=[divergence_residual],
                actual_error=divergence_residual,
            ),
            # Native DFSPH compares kg/m^3 internally, exactly as
            # SPlisHSPlasH: eta = percent * 0.01 * rho0. The report converts
            # this back to percent so the public diagnostic matches config.
            pressure_eta=self.config.max_density_error_percent * 0.01 * self.config.density0,
            divergence_eta=(self.config.max_divergence_error_percent * 0.01 * self.config.density0) / dt_used_f,
            density0=self.config.density0,
        )
        stats = report.as_stats()
        stats["steps"] = float(steps)
        stats["native_search_s"] = float(diagnostics[0])
        stats["native_omp_max_threads"] = float(diagnostics[2])
        stats["native_density_s"] = float(diagnostics[3])
        stats["native_divergence_s"] = float(diagnostics[14])
        stats["native_nonpressure_s"] = float(diagnostics[15])
        stats["native_cfl_s"] = float(diagnostics[16])
        stats["native_pressure_s"] = float(diagnostics[17])
        stats["native_integrate_emit_sort_s"] = float(diagnostics[18])
        stats["native_integrate_s"] = float(diagnostics[19])
        stats["native_sort_s"] = float(diagnostics[20])
        stats["native_bender_boundary_s"] = float(diagnostics[21])
        stats["native_bender_boundary_particles"] = float(diagnostics[22])
        stats["native_sorted"] = float(diagnostics[11])
        stats["native_boundary_particles"] = float(diagnostics[12])
        # Rigid-body vs static-container contact solve convergence.
        stats["native_rigid_contact_iterations"] = float(diagnostics[27])
        stats["native_rigid_contact_residual"] = float(diagnostics[28])
        stats["native_rigid_contact_s"] = float(diagnostics[29])
        stats["native_rigid_contact_count"] = float(diagnostics[30])
        self.last_step_report = report
        self.last_step_stats = stats
        self.last_step_diagnostics = report.as_diagnostics() | {
            "native_diagnostics": diagnostics,
        }

    def step(self, *, debug: bool = False) -> SimulationState:
        return self.run_steps(1, debug=debug)

    def run_steps(self, steps: int, *, debug: bool = False) -> SimulationState:
        del debug
        if steps <= 0:
            raise ValueError("steps must be positive")
        dt_used = float(jax.device_get(self.dt))
        t0 = perf_counter()
        carry = self._scan_fn(int(steps))(self._carry())
        self._store_carry(carry)
        self._positions.block_until_ready()
        elapsed = perf_counter() - t0
        self._record_step_report(elapsed, dt_used, int(steps))
        return self._snapshot_state(dt_used, step=int(steps))

    def _snapshot_state(self, dt_used: float, step: int = 1) -> SimulationState:
        return SimulationState(
            positions=self.positions,
            velocities=self.velocities,
            densities=self.densities,
            pressure=self.pressure,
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
