from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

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
from ...search.compact_nsearch import register_ffi_targets, target_name
from ...geometry.fluid_block import make_fluid_block
from ...runtime.config import DamBreakConfig
from ...runtime.jax_execution import JaxExecution, configure_compilation_cache
from ...runtime.state import SimulationState
from ...search.neighbors import create_neighbor_search
from .params import DFSPHParameters
from .report import DFSPHStepReport, SolverIterationReport
from .simulation_data import DFSPHSimulationData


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
        self._accelerations = self.execution.put_particles(jnp.zeros((capacity, 3), dtype=self.dtype))
        self._densities = self.execution.put_particles(
            jnp.full((capacity,), float(self.config.density0), dtype=self.dtype)
        )
        self._volumes = self.execution.put_particles(
            jnp.full((capacity,), float(self.config.fluid_volume), dtype=self.dtype)
        )
        self._masses = self.execution.put_particles(self._volumes * jnp.asarray(float(self.config.density0), dtype=self.dtype))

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
            self._boundary_plan = _build_boundary_map_plan(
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
        self.grid = self.neighbor_search.grid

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
            active_particle_count=self.active_particle_count,
        )
        self.dt = jnp.asarray(float(self.config.dt), dtype=self.dtype)
        self.simulation_data = DFSPHSimulationData.allocate(self.particle_capacity, self.dtype)
        self.simulation_data = DFSPHSimulationData(
            density_adv=self.execution.put_particles(self.simulation_data.density_adv),
            factors=self.execution.put_particles(self.simulation_data.factors),
            pressure_accel=self.execution.put_particles(self.simulation_data.pressure_accel),
            pressure_rho2=self.execution.put_particles(self.simulation_data.pressure_rho2),
            pressure_rho2_v=self.execution.put_particles(self.simulation_data.pressure_rho2_v),
        )
        self._step_fn = make_step_function(
            self._params,
            contact_plan=self._contact_plan,
            boundary_plan=self._boundary_plan,
            sort_interval=int(self.config.steps_per_z_sort),
        )
        self._density_fn = make_density_function(self._params, boundary_plan=self._boundary_plan)
        self._scan_cache: dict[int, object] = {}
        self.last_step_report: DFSPHStepReport | None = None
        self.last_step_stats: dict[str, float] = {}
        self.last_step_diagnostics: dict[str, object] = {}
        self._native_diagnostics = jnp.zeros((32,), dtype=self.dtype)
        self._step_index = jnp.asarray(0, dtype=jnp.int32)
        self._init_body_kinematics()
        self._neighbor_inspection = NativeNeighborInspection(
            boundary_kernel_weighted_sum=jnp.zeros((capacity,), dtype=self.dtype),
            total_neighbor_counts=jnp.zeros((capacity,), dtype=self.dtype),
            overflow_count=jnp.asarray(0, dtype=self.dtype),
        )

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
        return self._trim_particles(self.simulation_data.factors)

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
        )
        self._densities = self.execution.put_particles(densities)
        self.simulation_data.factors = self.execution.put_particles(factors)
        self._native_diagnostics = diagnostics
        self._neighbor_inspection = NativeNeighborInspection(
            boundary_kernel_weighted_sum=self._trim_particles(boundary_sum),
            total_neighbor_counts=self._trim_particles(neighbor_counts),
            overflow_count=jnp.asarray(0, dtype=self.dtype),
        )
        return self._neighbor_inspection

    def _require_neighbors(self):
        return self._neighbor_inspection

    def _carry(self) -> tuple[jax.Array, ...]:
        return (
            self._positions,
            self._velocities,
            self._accelerations,
            self._densities,
            self._masses,
            self._volumes,
            self._active_mask,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self.simulation_data.factors,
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
            self._accelerations,
            self._densities,
            self._masses,
            self._volumes,
            self._active_mask,
            self.simulation_data.pressure_rho2,
            self.simulation_data.pressure_rho2_v,
            self.simulation_data.factors,
            self.dt,
            self._step_index,
            self._native_diagnostics,
            self._body_positions,
            self._body_rotations,
            self._body_velocities,
            self._body_angular_velocities,
        ) = carry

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
            carry[10],
            carry[11],
            self.boundary_positions,
            self.boundary_volumes,
            carry[13],
            carry[14],
            carry[15],
            carry[16],
        )

    def _scan_fn(self, steps: int):
        steps = int(steps)
        fn = self._scan_cache.get(steps)
        if fn is not None:
            return fn

        def run(carry):
            def body(current, _):
                return self._single_step(current), None

            final, _ = jax.lax.scan(body, carry, xs=None, length=steps)
            return final

        fn = jax.jit(run, donate_argnums=(0,))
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


# --- merged from former step.py (DFSPH FFI orchestration) ---

_DIAGNOSTIC_SIZE = 32
_ROW_MAJOR_VEC = (0, 1)
_ROW_MAJOR_BATCH_MATRIX = (0, 1, 2)
_ROW_MAJOR_SCALAR = (0,)
_ROW_MAJOR_DT = ()
_ROW_MAJOR_MAP_CELLS = (0, 1)


def _boundary_mode(params: DFSPHParameters) -> int:
    return 1 if params.use_bender_boundary else 0


def _params_bender_bodies(params: DFSPHParameters) -> tuple[Bender2019RuntimeData, ...]:
    """Normalizes params.bender (single runtime data or a boundary set) to a tuple."""
    return bender_bodies(params.bender)


@dataclass(frozen=True, slots=True)
class _BoundaryMapPlan:
    """Static, per-scene volume-map buffers for the batched Bender boundary
    update, concatenated once with per-body offsets.  Built in ``__init__`` and
    captured in the step closure so no map data is re-materialized or copied
    inside the jitted step -- only the per-step body kinematics vary."""

    body_count: int
    box_min: jax.Array
    box_max: jax.Array
    map_domain_min: jax.Array
    map_domain_max: jax.Array
    map_resolution: jax.Array
    map_cell_size: jax.Array
    map_inv_cell_size: jax.Array
    map_cell_offsets: jax.Array
    map_cells: jax.Array
    node_offsets: jax.Array
    signed_distance_nodes: jax.Array
    volume_nodes: jax.Array
    support_radius: jax.Array
    particle_radius: jax.Array
    map_thickness: jax.Array
    solid_inside: jax.Array
    closed_faces: jax.Array


def _build_boundary_map_plan(
    bodies: tuple[Bender2019RuntimeData, ...], dtype
) -> _BoundaryMapPlan:
    """Concatenate every body's ragged volume-map buffers with offsets, once."""
    int32 = jnp.int32
    map_cell_offsets = [0]
    node_offsets = [0]
    cells_parts: list[jax.Array] = []
    sdf_parts: list[jax.Array] = []
    vol_parts: list[jax.Array] = []
    for body in bodies:
        cells = jnp.asarray(body.map_cells, dtype=int32)
        sdf = jnp.asarray(body.signed_distance_nodes, dtype=dtype)
        vol = jnp.asarray(body.boundary_volume_nodes, dtype=dtype)
        cells_parts.append(cells)
        sdf_parts.append(sdf)
        vol_parts.append(vol)
        map_cell_offsets.append(map_cell_offsets[-1] + cells.shape[0])
        node_offsets.append(node_offsets[-1] + sdf.shape[0])

    real3 = lambda attr: jnp.stack([jnp.asarray(getattr(b, attr), dtype=dtype) for b in bodies])
    return _BoundaryMapPlan(
        body_count=len(bodies),
        box_min=real3("box_min"),
        box_max=real3("box_max"),
        map_domain_min=real3("map_domain_min"),
        map_domain_max=real3("map_domain_max"),
        map_resolution=jnp.stack([jnp.asarray(b.map_resolution, dtype=int32) for b in bodies]),
        map_cell_size=real3("map_cell_size"),
        map_inv_cell_size=real3("map_inv_cell_size"),
        map_cell_offsets=jnp.asarray(map_cell_offsets, dtype=int32),
        map_cells=jnp.concatenate(cells_parts, axis=0),
        node_offsets=jnp.asarray(node_offsets, dtype=int32),
        signed_distance_nodes=jnp.concatenate(sdf_parts, axis=0),
        volume_nodes=jnp.concatenate(vol_parts, axis=0),
        support_radius=jnp.asarray([float(b.support_radius) for b in bodies], dtype=dtype),
        particle_radius=jnp.asarray([float(b.particle_radius) for b in bodies], dtype=dtype),
        map_thickness=jnp.asarray([float(b.map_thickness) for b in bodies], dtype=dtype),
        solid_inside=jnp.asarray([int(bool(b.solid_inside)) for b in bodies], dtype=int32),
        closed_faces=jnp.asarray(
            [[int(bool(f)) for f in b.closed_faces] for b in bodies], dtype=int32
        ),
    )


def _boundary_update_all(
    plan: _BoundaryMapPlan,
    positions: jax.Array,
    velocities: jax.Array,
    active: jax.Array,
    active_count: int,
    *,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    dtype,
    diag_aval,
) -> tuple[jax.Array, ...]:
    """Batched Bender boundary update: all bodies in one native call, driven by
    the pre-built static ``plan``.  Only the per-step body kinematics enter the
    graph; the volume-map buffers are captured constants.  Outputs are the
    body-major ``[B*N, .]`` boundary buffers the fluid kernels index, plus the
    (shared) copied-through fluid positions/velocities.
    """
    body_count = plan.body_count
    n = positions.shape[0]
    vec_aval = jax.ShapeDtypeStruct((body_count * n, 3), dtype)
    scal_aval = jax.ShapeDtypeStruct((body_count * n,), dtype)
    fluid_vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    return _ffi_call(
        target_name("hagelslag_bender_boundary_update_all", dtype),
        (
            fluid_vec_aval,   # positions_out
            fluid_vec_aval,   # velocities_out
            vec_aval,         # boundary_positions
            scal_aval,        # boundary_volumes
            vec_aval,         # boundary_velocities
            vec_aval,         # boundary_normals
            diag_aval,
        ),
        positions,
        velocities,
        active,
        body_positions,
        body_rotations.reshape((body_count, 9)),
        body_velocities,
        body_angular_velocities,
        plan.box_min,
        plan.box_max,
        plan.map_domain_min,
        plan.map_domain_max,
        plan.map_resolution,
        plan.map_cell_size,
        plan.map_inv_cell_size,
        plan.map_cell_offsets,
        plan.map_cells,
        plan.node_offsets,
        plan.signed_distance_nodes,
        plan.volume_nodes,
        plan.support_radius,
        plan.particle_radius,
        plan.map_thickness,
        plan.solid_inside,
        plan.closed_faces,
        dtype=dtype,
        attrs={"active_count": int(active_count)},
        has_side_effect=False,
        input_layouts=(
            _ROW_MAJOR_VEC,     # positions
            _ROW_MAJOR_VEC,     # velocities
            _ROW_MAJOR_SCALAR,  # active
            _ROW_MAJOR_VEC,     # rigid_position
            _ROW_MAJOR_VEC,     # rigid_rotation [B,9]
            _ROW_MAJOR_VEC,     # rigid_velocity
            _ROW_MAJOR_VEC,     # rigid_angular_velocity
            _ROW_MAJOR_VEC,     # box_min
            _ROW_MAJOR_VEC,     # box_max
            _ROW_MAJOR_VEC,     # map_domain_min
            _ROW_MAJOR_VEC,     # map_domain_max
            _ROW_MAJOR_VEC,     # map_resolution
            _ROW_MAJOR_VEC,     # map_cell_size
            _ROW_MAJOR_VEC,     # map_inv_cell_size
            _ROW_MAJOR_SCALAR,  # map_cell_offsets
            _ROW_MAJOR_MAP_CELLS,  # map_cells
            _ROW_MAJOR_SCALAR,  # node_offsets
            _ROW_MAJOR_SCALAR,  # signed_distance_nodes
            _ROW_MAJOR_SCALAR,  # volume_nodes
            _ROW_MAJOR_SCALAR,  # support_radius
            _ROW_MAJOR_SCALAR,  # particle_radius
            _ROW_MAJOR_SCALAR,  # map_thickness
            _ROW_MAJOR_SCALAR,  # solid_inside
            _ROW_MAJOR_VEC,     # closed_faces [B,6]
        ),
        output_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
        ),
        input_output_aliases={0: 0, 1: 1},
    )


def _boundary_update_one(
    body: Bender2019RuntimeData,
    positions: jax.Array,
    velocities: jax.Array,
    active: jax.Array,
    active_count: int,
    *,
    position: jax.Array,
    rotation: jax.Array,
    velocity: jax.Array,
    angular_velocity: jax.Array,
    dtype,
    diag_aval,
) -> tuple[jax.Array, ...]:
    """Single-body Bender boundary update, as a one-body case of the batched
    path so both share one code path. Returns (positions_out, velocities_out,
    boundary_positions, boundary_volumes, boundary_velocities, boundary_normals,
    diagnostics)."""
    return _boundary_update_all(
        _build_boundary_map_plan((body,), dtype),
        positions,
        velocities,
        active,
        active_count,
        body_positions=position[None, :],
        body_rotations=rotation[None, :, :],
        body_velocities=velocity[None, :],
        body_angular_velocities=angular_velocity[None, :],
        dtype=dtype,
        diag_aval=diag_aval,
    )


def _boundary_buffers(
    params: DFSPHParameters,
    boundary_plan: "_BoundaryMapPlan | None",
    positions: jax.Array,
    velocities: jax.Array,
    active: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Computes the per-body boundary contact points/volumes/velocities/normals.

    Also returns the unchanged fluid positions/velocities. Bodies are visited
    in order over the same fluid particle state.

    Returns stacked [B*N, .] buffers laid out body-major so the native solve can
    index body b, particle i at slot b*N + i. For the static (Akinci) path the
    externally supplied boundary particle buffers are returned unchanged.
    """
    if not params.use_bender_boundary:
        return (
            positions,
            velocities,
            boundary_positions,
            boundary_volumes,
            jnp.zeros(boundary_positions.shape, dtype=dtype),
            jnp.zeros(boundary_positions.shape, dtype=dtype),
            jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype),
        )
    (
        positions,
        velocities,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        boundary_normals,
        diag_total,
    ) = _boundary_update_all(
        boundary_plan,
        positions,
        velocities,
        active,
        int(params.active_count),
        body_positions=body_positions,
        body_rotations=body_rotations,
        body_velocities=body_velocities,
        body_angular_velocities=body_angular_velocities,
        dtype=dtype,
        diag_aval=diag_aval,
    )
    return positions, velocities, boundary_positions, boundary_volumes, boundary_velocities, boundary_normals, diag_total


def _ffi_call(
    target_name: str,
    result_shape_dtypes,
    *args,
    dtype,
    attrs: dict[str, object],
    has_side_effect: bool,
    input_layouts,
    output_layouts,
    input_output_aliases: dict[int, int] | None = None,
):
    register_ffi_targets(dtype)
    return jax.ffi.ffi_call(
        target_name,
        result_shape_dtypes,
        has_side_effect=has_side_effect,
        vmap_method="sequential",
        input_layouts=input_layouts,
        output_layouts=output_layouts,
        input_output_aliases=input_output_aliases,
    )(*args, **attrs)


def _boundary_point_velocities(
    boundary_positions: jax.Array,
    body_positions: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_count: int,
) -> jax.Array:
    """Rigid velocity ``v_b + omega_b x (p - x_b)`` at every boundary point.

    Works directly in the flat ``[B*N, 3]`` body-major layout: each body's
    ``(x, v, omega)`` is broadcast to its ``N`` boundary rows via ``repeat``,
    so no dense ``[B, N, 3]`` intermediate is ever materialized.  This keeps the
    peak memory of the fluid<->boundary coupling at one ``[B*N, 3]`` array
    instead of several, which is what makes many-body FSI feasible.
    """
    samples_per_body = boundary_positions.shape[0] // body_count
    body_position = jnp.repeat(body_positions, samples_per_body, axis=0)
    body_velocity = jnp.repeat(body_velocities, samples_per_body, axis=0)
    body_angular = jnp.repeat(body_angular_velocities, samples_per_body, axis=0)
    return body_velocity + jnp.cross(body_angular, boundary_positions - body_position)


def _world_inertia_inverse(body_inertia_inverse: jax.Array, rotation: jax.Array) -> jax.Array:
    """World-frame inverse inertia for local-to-world rotation ``R``."""
    return rotation @ body_inertia_inverse @ rotation.T


def _integrate_rigid_bodies(
    params: DFSPHParameters,
    contact_plan,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_world_inertia_inverse: jax.Array,
    body_inv_mass: jax.Array,
    dt: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Resolves all body/container contacts with the shared native
    generator+solver, then integrates all poses.  This is the same
    ``SolveNativeRigidContacts`` path the rigid-only stepper uses; no contact
    rows are assembled in JAX."""
    bodies = _params_bender_bodies(params)
    if contact_plan is None or not any(body.rigid_body.dynamic for body in bodies):
        zero_diag = jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype)
        return body_positions, body_rotations, body_velocities, body_angular_velocities, zero_diag

    body_velocities, body_angular_velocities, static_diag = solve_native_rigid_contacts(
        contact_plan,
        body_inv_mass,
        body_world_inertia_inverse,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        dt,
        tolerance=float(params.bender_constraint_tolerance),
        max_iterations=int(params.bender_constraint_max_iterations),
    )
    dynamic = jnp.asarray([body.rigid_body.dynamic for body in bodies], dtype=jnp.bool_)
    body_positions, body_rotations = integrate_kinematics_batch(
        body_positions, body_rotations, body_velocities, body_angular_velocities, dynamic, dt
    )
    return body_positions, body_rotations, body_velocities, body_angular_velocities, static_diag


def step(
    params: DFSPHParameters,
    *,
    positions: jax.Array,
    velocities: jax.Array,
    accelerations: jax.Array,
    densities: jax.Array,
    masses: jax.Array,
    volumes: jax.Array,
    active: jax.Array,
    pressure_rho2: jax.Array,
    pressure_rho2_v: jax.Array,
    factors: jax.Array,
    dt: jax.Array,
    step_index: jax.Array,
    boundary_positions: jax.Array,
    boundary_volumes: jax.Array,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    contact_plan=None,
    boundary_plan=None,
    sort_interval: int = 0,
) -> tuple[jax.Array, ...]:
    n = int(positions.shape[0])
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    dtype = positions.dtype
    boundary_mode = _boundary_mode(params)
    body_count = int(body_positions.shape[0])
    rigid_bodies = _params_bender_bodies(params)
    if rigid_bodies:
        body_inv_mass = jnp.asarray(
            [1.0 / float(body.rigid_body.mass) if body.rigid_body.dynamic else 0.0 for body in rigid_bodies],
            dtype=dtype,
        )
        body_dynamic = jnp.asarray([body.rigid_body.dynamic for body in rigid_bodies], dtype=jnp.bool_)
        body_world_inertia_inverse = jnp.stack(
            [
                _world_inertia_inverse(
                    jnp.asarray(body.rigid_body.body_inertia_inverse, dtype=dtype), body_rotations[index]
                )
                for index, body in enumerate(rigid_bodies)
            ],
            axis=0,
        )
    else:
        body_inv_mass = jnp.zeros((body_count,), dtype=dtype)
        body_dynamic = jnp.zeros((body_count,), dtype=jnp.bool_)
        body_world_inertia_inverse = jnp.zeros((body_count, 3, 3), dtype=dtype)
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    scal_aval = jax.ShapeDtypeStruct((n,), dtype)
    bool_aval = jax.ShapeDtypeStruct((n,), jnp.bool_)
    dt_aval = jax.ShapeDtypeStruct((), dtype)
    body_vec_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    positions, velocities, boundary_positions, boundary_volumes, boundary_velocities, _boundary_normals, boundary_diag = _boundary_buffers(
        params,
        boundary_plan,
        positions,
        velocities,
        active,
        boundary_positions,
        boundary_volumes,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        dtype=dtype,
        diag_aval=diag_aval,
    )

    search_diag = _ffi_call(
        target_name("hagelslag_search_update", dtype),
        diag_aval,
        positions,
        active,
        boundary_positions,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
        },
        has_side_effect=True,
        input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC),
        output_layouts=_ROW_MAJOR_SCALAR,
    )
    densities, factors, neighbor_counts, _, density_diag = _ffi_call(
        target_name("hagelslag_dfsph_density_factor", dtype),
        (scal_aval, scal_aval, scal_aval, scal_aval, diag_aval),
        positions,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        search_diag,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "boundary_body_count": body_count,
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
        output_layouts=(
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
    )

    velocities_div, pressure_rho2_v, body_force_div, body_torque_div, div_diag = _ffi_call(
        target_name("hagelslag_dfsph_divergence_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions,
        velocities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
        body_positions,
        body_inv_mass,
        body_world_inertia_inverse,
        body_dynamic,
        factors,
        pressure_rho2_v,
        neighbor_counts,
        dt,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "boundary_body_count": body_count,
            "max_iterations": int(params.max_divergence_iterations),
            "min_iterations": int(params.min_divergence_iterations),
            "max_error_percent": float(params.max_divergence_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_divergence_warmstart)),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,     # positions
            _ROW_MAJOR_VEC,     # velocities
            _ROW_MAJOR_SCALAR,  # volumes
            _ROW_MAJOR_SCALAR,  # active
            _ROW_MAJOR_VEC,     # boundary_positions
            _ROW_MAJOR_SCALAR,  # boundary_volumes
            _ROW_MAJOR_VEC,     # boundary_velocities
            _ROW_MAJOR_VEC,     # body_positions
            _ROW_MAJOR_SCALAR,  # body_inv_mass
            _ROW_MAJOR_BATCH_MATRIX,  # body_world_inertia_inverse
            _ROW_MAJOR_SCALAR,  # body_dynamic
            _ROW_MAJOR_SCALAR,  # factors
            _ROW_MAJOR_SCALAR,  # pressure_rho2_v
            _ROW_MAJOR_SCALAR,  # neighbor_counts
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 12: 1},
    )

    dynamic_mask = body_dynamic[:, None].astype(dtype)
    body_velocities_div = body_velocities + dynamic_mask * dt * body_inv_mass[:, None] * body_force_div
    body_angular_velocities_div = body_angular_velocities + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque_div
    )
    if params.use_bender_boundary:
        boundary_velocities_div = _boundary_point_velocities(
            boundary_positions, body_positions, body_velocities_div,
            body_angular_velocities_div, body_count,
        )
    else:
        boundary_velocities_div = boundary_velocities

    accelerations, body_force_np, body_torque_np, force_diag = _ffi_call(
        target_name("hagelslag_nonpressure_forces", dtype),
        (vec_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions,
        velocities_div,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities_div,
        body_positions,
        body_angular_velocities_div,
        body_inv_mass,
        body_world_inertia_inverse,
        body_dynamic,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "boundary_body_count": body_count,
            "viscosity": float(params.viscosity),
            "boundary_viscosity": float(params.boundary_viscosity),
            "viscosity_method": int(params.viscosity_method),
            "gravity_x": float(params.gravity[0]),
            "gravity_y": float(params.gravity[1]),
            "gravity_z": float(params.gravity[2]),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,     # positions
            _ROW_MAJOR_VEC,     # velocities
            _ROW_MAJOR_SCALAR,  # densities
            _ROW_MAJOR_SCALAR,  # volumes
            _ROW_MAJOR_SCALAR,  # active
            _ROW_MAJOR_VEC,     # boundary_positions
            _ROW_MAJOR_SCALAR,  # boundary_volumes
            _ROW_MAJOR_VEC,     # boundary_velocities
            _ROW_MAJOR_VEC,     # body_positions
            _ROW_MAJOR_VEC,     # body_angular_velocities
            _ROW_MAJOR_SCALAR,  # body_inv_mass
            _ROW_MAJOR_BATCH_MATRIX,  # body_world_inertia_inverse
            _ROW_MAJOR_SCALAR,  # body_dynamic
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
    )

    dt_next, cfl_diag = _ffi_call(
        target_name("hagelslag_cfl_update", dtype),
        (dt_aval, diag_aval),
        velocities_div,
        accelerations,
        active,
        dt,
        dtype=dtype,
        attrs={
            "active_count": active_count,
            "particle_diameter": float(params.particle_diameter),
            "cfl_factor": float(params.cfl_factor),
            "dt_min": float(params.cfl_min_time_step_size),
            "dt_max": float(params.cfl_max_time_step_size),
        },
        has_side_effect=False,
        input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_DT),
        output_layouts=(_ROW_MAJOR_DT, _ROW_MAJOR_SCALAR),
    )

    body_velocities_free = body_velocities_div + dynamic_mask * dt * (
        jnp.asarray(params.gravity, dtype=dtype)[None, :]
        + body_inv_mass[:, None] * body_force_np
    )
    body_angular_velocities_free = body_angular_velocities_div + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque_np
    )
    if params.use_bender_boundary:
        boundary_velocities_pressure = _boundary_point_velocities(
            boundary_positions, body_positions, body_velocities_free,
            body_angular_velocities_free, body_count,
        )
    else:
        boundary_velocities_pressure = boundary_velocities

    velocities_adv = velocities_div + dt * accelerations
    velocities_pressure, pressure_rho2, body_force_p, body_torque_p, pressure_diag = _ffi_call(
        target_name("hagelslag_dfsph_pressure_solve", dtype),
        (vec_aval, scal_aval, body_vec_aval, body_vec_aval, diag_aval),
        positions,
        velocities_adv,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities_pressure,
        body_positions,
        body_inv_mass,
        body_world_inertia_inverse,
        body_dynamic,
        factors,
        pressure_rho2,
        dt,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "density0": density0,
            "active_count": active_count,
            "boundary_mode": boundary_mode,
            "boundary_body_count": body_count,
            "max_iterations": int(params.max_pressure_iterations),
            "min_iterations": int(params.min_pressure_iterations),
            "max_error_percent": float(params.max_density_error_percent),
            "jacobi_omega": float(params.jacobi_omega),
            "warmstart": int(bool(params.enable_pressure_warmstart)),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,     # positions
            _ROW_MAJOR_VEC,     # velocities
            _ROW_MAJOR_SCALAR,  # densities
            _ROW_MAJOR_SCALAR,  # volumes
            _ROW_MAJOR_SCALAR,  # active
            _ROW_MAJOR_VEC,     # boundary_positions
            _ROW_MAJOR_SCALAR,  # boundary_volumes
            _ROW_MAJOR_VEC,     # boundary_velocities
            _ROW_MAJOR_VEC,     # body_positions
            _ROW_MAJOR_SCALAR,  # body_inv_mass
            _ROW_MAJOR_BATCH_MATRIX,  # body_world_inertia_inverse
            _ROW_MAJOR_SCALAR,  # body_dynamic
            _ROW_MAJOR_SCALAR,  # factors
            _ROW_MAJOR_SCALAR,  # pressure_rho2
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 13: 1},
    )

    # Advance rigid velocities with the equal-and-opposite interface reaction.
    body_force = body_force_p
    body_torque = body_torque_p
    velocities_for_integrate = velocities_pressure
    body_velocities = body_velocities_free + dynamic_mask * dt * body_inv_mass[:, None] * body_force
    body_angular_velocities = body_angular_velocities_free + dynamic_mask * dt * jnp.einsum(
        "bij,bj->bi", body_world_inertia_inverse, body_torque
    )
    (
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        static_diag,
    ) = _integrate_rigid_bodies(
        params,
        contact_plan,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        body_world_inertia_inverse,
        body_inv_mass,
        dt,
        dtype=dtype,
        diag_aval=diag_aval,
    )

    (
        positions,
        velocities,
        densities,
        masses,
        volumes,
        factors,
        pressure_rho2,
        pressure_rho2_v,
        active,
        sort_diag,
    ) = _ffi_call(
        target_name("hagelslag_integrate_emit_sort", dtype),
        (vec_aval, vec_aval, scal_aval, scal_aval, scal_aval, scal_aval, scal_aval, scal_aval, bool_aval, diag_aval),
        positions,
        velocities_for_integrate,
        densities,
        masses,
        volumes,
        factors,
        pressure_rho2,
        pressure_rho2_v,
        active,
        dt,
        step_index,
        dtype=dtype,
        attrs={
            "cache_id": cache_id,
            "support_radius": support_radius,
            "active_count": active_count,
            "sort_interval": int(sort_interval),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
        ),
        input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
    )

    diagnostics = boundary_diag + search_diag + density_diag + div_diag + force_diag + cfl_diag + pressure_diag + sort_diag + static_diag
    velocity_sq = jnp.sum(velocities * velocities, axis=1)
    max_velocity = jnp.sqrt(jnp.max(jnp.where(active, velocity_sq, 0.0)))
    diagnostics = diagnostics.at[13].set(max_velocity)
    return (
        positions,
        velocities,
        accelerations,
        densities,
        masses,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factors,
        dt_next,
        step_index + jnp.asarray(1, dtype=jnp.int32),
        diagnostics,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    )


def make_step_function(params: DFSPHParameters, *, contact_plan=None, boundary_plan=None, sort_interval: int = 0):
    def fn(
        positions,
        velocities,
        accelerations,
        densities,
        masses,
        volumes,
        active,
        pressure_rho2,
        pressure_rho2_v,
        factors,
        dt,
        step_index,
        boundary_positions,
        boundary_volumes,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    ):
        return step(
            params,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            densities=densities,
            masses=masses,
            volumes=volumes,
            active=active,
            pressure_rho2=pressure_rho2,
            pressure_rho2_v=pressure_rho2_v,
            factors=factors,
            dt=dt,
            step_index=step_index,
            boundary_positions=boundary_positions,
            boundary_volumes=boundary_volumes,
            body_positions=body_positions,
            body_rotations=body_rotations,
            body_velocities=body_velocities,
            body_angular_velocities=body_angular_velocities,
            contact_plan=contact_plan,
            boundary_plan=boundary_plan,
            sort_interval=sort_interval,
        )

    return jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))


def make_density_function(params: DFSPHParameters, *, boundary_plan=None):
    n = int(params.particle_count)
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    boundary_mode = _boundary_mode(params)
    body_count = max(len(_params_bender_bodies(params)), 1)

    def fn(
        positions: jax.Array,
        velocities: jax.Array,
        volumes: jax.Array,
        active: jax.Array,
        boundary_positions: jax.Array,
        boundary_volumes: jax.Array,
        body_positions: jax.Array,
        body_rotations: jax.Array,
        body_velocities: jax.Array,
        body_angular_velocities: jax.Array,
    ):
        dtype = positions.dtype
        diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
        scal_aval = jax.ShapeDtypeStruct((n,), dtype)
        positions, _velocities_now, boundary_positions_now, boundary_volumes_now, _, _, boundary_diag = _boundary_buffers(
            params,
            boundary_plan,
            positions,
            velocities,
            active,
            boundary_positions,
            boundary_volumes,
            body_positions,
            body_rotations,
            body_velocities,
            body_angular_velocities,
            dtype=dtype,
            diag_aval=diag_aval,
        )

        search_diag = _ffi_call(
            target_name("hagelslag_search_update", dtype),
            diag_aval,
            positions,
            active,
            boundary_positions_now,
            dtype=dtype,
            attrs={
                "cache_id": cache_id,
                "support_radius": support_radius,
                "active_count": active_count,
                "boundary_mode": boundary_mode,
            },
            has_side_effect=True,
            input_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC),
            output_layouts=_ROW_MAJOR_SCALAR,
        )
        densities, factors, neighbor_counts, boundary_kernel_sum, density_diag = _ffi_call(
            target_name("hagelslag_dfsph_density_factor", dtype),
            (scal_aval, scal_aval, scal_aval, scal_aval, diag_aval),
            positions,
            volumes,
            active,
            boundary_positions_now,
            boundary_volumes_now,
            search_diag,
            dtype=dtype,
            attrs={
                "cache_id": cache_id,
                "support_radius": support_radius,
                "density0": density0,
                "active_count": active_count,
                "boundary_mode": boundary_mode,
                "boundary_body_count": body_count,
            },
            has_side_effect=True,
            input_layouts=(
                _ROW_MAJOR_VEC,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_VEC,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
            ),
            output_layouts=(
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
                _ROW_MAJOR_SCALAR,
            ),
        )
        return densities, factors, neighbor_counts, boundary_kernel_sum, boundary_diag + search_diag + density_diag

    return jax.jit(fn)
