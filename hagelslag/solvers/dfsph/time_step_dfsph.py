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
from ...boundaries.rigid_body import RigidBodyState, stack_kinematics
from ...boundaries.volume_map import box_signed_distance_and_normal, open_box_signed_distance_and_normal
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
            sort_interval=int(self.config.steps_per_z_sort),
        )
        self._density_fn = make_density_function(self._params)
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
        # Rigid-body no-slip contact solve convergence (Gauss-Seidel).
        stats["native_noslip_iterations"] = float(diagnostics[24])
        stats["native_noslip_residual"] = float(diagnostics[25])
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
_ROW_MAJOR_SCALAR = (0,)
_ROW_MAJOR_DT = ()
_ROW_MAJOR_MAP_CELLS = (0, 1)


def _boundary_mode(params: DFSPHParameters) -> int:
    return 1 if params.use_bender_boundary else 0


def _params_bender_bodies(params: DFSPHParameters) -> tuple[Bender2019RuntimeData, ...]:
    """Normalizes params.bender (single runtime data or a boundary set) to a tuple."""
    return bender_bodies(params.bender)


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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Runs the single-body Bender boundary update. Rigid kinematics are supplied
    explicitly (from the carry) so a moving body uses its current pose.

    Returns (positions_out, velocities_out, boundary_positions, boundary_volumes,
    boundary_velocities, boundary_normals, diagnostics). positions_out/
    velocities_out are the fluid particle positions/velocities, corrected in
    place for any particle that tunneled through this boundary in one step
    (SPlisHSPlasH's "particle in boundary" push-back-and-zero-velocity fallback,
    _bender_boundary.cpp). boundary_normals is the world-space outward
    (fluid-side) unit normal at each contact point (zero where no contact),
    consumed by the rigid-body no-slip contact solver.
    """
    return _ffi_call(
        target_name("hagelslag_bender_boundary_update", dtype),
        (
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct((positions.shape[0],), dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            jax.ShapeDtypeStruct(positions.shape, dtype),
            diag_aval,
        ),
        positions,
        velocities,
        active,
        position,
        rotation,
        velocity,
        angular_velocity,
        body.box_min,
        body.box_max,
        body.map_domain_min,
        body.map_domain_max,
        body.map_resolution,
        body.map_cell_size,
        body.map_inv_cell_size,
        body.map_cells,
        body.signed_distance_nodes,
        body.boundary_volume_nodes,
        dtype=dtype,
        attrs={
            "active_count": int(active_count),
            "support_radius": float(body.support_radius),
            "particle_radius": float(body.particle_radius),
            "map_thickness": float(body.map_thickness),
            "solid_inside": int(bool(body.solid_inside)),
            "closed_face_0": int(bool(body.closed_faces[0])),
            "closed_face_1": int(bool(body.closed_faces[1])),
            "closed_face_2": int(bool(body.closed_faces[2])),
            "closed_face_3": int(bool(body.closed_faces[3])),
            "closed_face_4": int(bool(body.closed_faces[4])),
            "closed_face_5": int(bool(body.closed_faces[5])),
        },
        has_side_effect=False,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_MAP_CELLS,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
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


def _boundary_buffers(
    params: DFSPHParameters,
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

    Also returns the fluid positions/velocities, corrected for any particle
    that tunneled through a boundary in one step (SPlisHSPlasH's "particle in
    boundary" push-back-and-zero-velocity fallback). Bodies are visited in
    order and each sees the previous body's correction, matching SPlisHSPlasH's
    `for pid < nBoundaries` loop over the same fluid particle state.

    Returns stacked [B*N, .] buffers laid out body-major so the native solve can
    index body b, particle i at slot b*N + i. boundary_normals is the world-space
    outward contact normal per (body, particle), consumed by the rigid-body
    no-slip contact solver. For the static (Akinci) path the externally supplied
    boundary particle buffers are returned unchanged.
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
    bodies = _params_bender_bodies(params)
    positions_list: list[jax.Array] = []
    volumes_list: list[jax.Array] = []
    velocities_list: list[jax.Array] = []
    normals_list: list[jax.Array] = []
    diag_total = jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype)
    for b, body in enumerate(bodies):
        positions, velocities, pos_b, vol_b, vel_b, nrm_b, diag_b = _boundary_update_one(
            body,
            positions,
            velocities,
            active,
            int(params.active_count),
            position=body_positions[b],
            rotation=body_rotations[b],
            velocity=body_velocities[b],
            angular_velocity=body_angular_velocities[b],
            dtype=dtype,
            diag_aval=diag_aval,
        )
        positions_list.append(pos_b)
        volumes_list.append(vol_b)
        velocities_list.append(vel_b)
        normals_list.append(nrm_b)
        diag_total = diag_total + diag_b
    boundary_positions = jnp.concatenate(positions_list, axis=0)
    boundary_volumes = jnp.concatenate(volumes_list, axis=0)
    boundary_velocities = jnp.concatenate(velocities_list, axis=0)
    boundary_normals = jnp.concatenate(normals_list, axis=0)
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


def _world_inertia_inverse(body_inertia_inverse: jax.Array, rotation: jax.Array) -> jax.Array:
    """World-frame inverse inertia = R.T @ I_body^-1 @ R, matching
    RigidBodyState.world_inertia_inverse (local_to_world = rotation.T)."""
    local_to_world = rotation.T
    return local_to_world @ body_inertia_inverse @ local_to_world.T


def _solve_until_converged(initial_state, solve_iteration, tolerance, max_iterations, dtype):
    """Runs solve_iteration(state)->(state, residual) until residual <= tolerance
    or max_iterations is reached, via jax.lax.while_loop. Restored from the
    deleted rigid_dynamics.py; drives bender_constraint_tolerance/_max_iterations."""
    tolerance = jnp.asarray(tolerance, dtype=dtype)
    max_iterations = jnp.asarray(max_iterations, dtype=jnp.int32)

    def cond_fn(carry):
        iteration, residual, _ = carry
        return jnp.logical_and(iteration < max_iterations, residual > tolerance)

    def body_fn(carry):
        iteration, _, state = carry
        state, residual = solve_iteration(state)
        return iteration + 1, residual, state

    _, _, final_state = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (jnp.asarray(0, dtype=jnp.int32), jnp.asarray(jnp.inf, dtype=dtype), initial_state),
    )
    return final_state


def _query_bender_box_signed_distance_and_normal(body, local_x):
    """Signed distance + outward normal of local point(s) against a body's box,
    honoring closed_faces and solid_inside. Restored from rigid_dynamics.py."""
    if all(body.closed_faces):
        dist, normal = box_signed_distance_and_normal(local_x, body.box_min, body.box_max, body.map_thickness)
    else:
        dist, normal = open_box_signed_distance_and_normal(
            local_x,
            body.box_min,
            body.box_max,
            jnp.asarray(body.closed_faces, dtype=jnp.bool_),
            body.map_thickness,
        )
    if body.solid_inside:
        dist = -dist
        normal = -normal
    return dist, normal


def _apply_static_surface_contact_impulses(
    rigid_body,
    contact_points,
    normals,
    static_velocities,
    contact_mask,
    tolerance,
    max_iterations,
    distances,
    dt,
):
    """Impulse-based non-penetration contact between a dynamic body's surface
    samples and a static body, solved PER SAMPLE (not lumped per face).

    Each penetrating surface sample is an independent unilateral normal
    constraint applied at its own contact point ``rel = sample - com``. A
    Gauss-Seidel sweep (jax.lax.scan) accumulates a non-negative normal impulse
    lambda_i per sample that drives each sample's contact-point separating
    velocity to zero (v_n >= 0). Because the sweep is sequential, once the
    leading samples cancel the body's approach velocity the remaining coincident
    samples see v_n = 0 and add no further impulse -- a redundant distributed
    contact does not over-correct. The contact being distributed across the
    whole patch is exactly what holds a body resting flat on a surface: the
    reaction spreads over the contact area, the net torque about the centre of
    mass is zero for a symmetric contact, and a genuinely off-centre/tilted
    contact produces the correct restoring torque. Every impulse acts at its
    true lever arm ``inertia_inverse @ (rel x impulse)``, so linear and angular
    momentum stay consistent. This is the pure velocity-level non-penetration
    constraint (v_n -> 0): no per-face lumping, no gating on approach velocity,
    no empirical stabilization factor."""
    del dt
    inv_mass = jnp.where(rigid_body.dynamic, 1.0 / jnp.maximum(rigid_body.mass, 1.0e-12), 0.0)
    inertia_inverse = rigid_body.world_inertia_inverse()
    rel = contact_points - rigid_body.position[None, :]
    active = contact_mask & (distances <= 0.0)
    # Effective normal mass per sample: k = inv_mass + n . ((I^-1 (r x n)) x r).
    rel_cross_n = jnp.cross(rel, normals)
    ang = rel_cross_n @ inertia_inverse.T
    eff = inv_mass + jnp.sum(normals * jnp.cross(ang, rel), axis=1)
    eff = jnp.where(active, eff, 1.0)
    n_samples = contact_points.shape[0]
    indices = jnp.arange(n_samples, dtype=jnp.int32)

    def solve_sample(carry, i):
        velocity, angular_velocity, lambdas = carry
        n = normals[i]
        r = rel[i]
        contact_v = velocity + jnp.cross(angular_velocity, r)
        v_n = jnp.dot(contact_v - static_velocities[i], n)
        delta = jnp.where(active[i], -v_n / eff[i], 0.0)
        new_lambda = jnp.maximum(lambdas[i] + delta, 0.0)
        delta = new_lambda - lambdas[i]
        impulse = delta * n
        velocity = velocity + inv_mass * impulse
        angular_velocity = angular_velocity + inertia_inverse @ jnp.cross(r, impulse)
        lambdas = lambdas.at[i].set(new_lambda)
        return (velocity, angular_velocity, lambdas), None

    def solve_iteration(state):
        velocity, angular_velocity, lambdas = state
        (velocity, angular_velocity, lambdas), _ = jax.lax.scan(
            solve_sample, (velocity, angular_velocity, lambdas), indices
        )
        # Residual: worst remaining inward (penetrating) contact velocity.
        contact_v = velocity[None, :] + jnp.cross(
            jnp.broadcast_to(angular_velocity, rel.shape), rel
        )
        v_n = jnp.sum((contact_v - static_velocities) * normals, axis=1)
        residual = jnp.max(jnp.where(active, jnp.maximum(-v_n, 0.0), 0.0))
        return (velocity, angular_velocity, lambdas), residual

    velocity, angular_velocity, _ = _solve_until_converged(
        (rigid_body.velocity, rigid_body.angular_velocity, jnp.zeros(n_samples, dtype=rigid_body.position.dtype)),
        solve_iteration,
        tolerance=tolerance,
        max_iterations=max_iterations,
        dtype=rigid_body.position.dtype,
    )
    return rigid_body.with_kinematics(velocity=velocity, angular_velocity=angular_velocity)


def _resolve_static_bender_surface_contacts(dynamic_body, static_bodies, tolerance, max_iterations, dt):
    """Resolves a dynamic body's surface samples against each static body as
    per-sample impulse-based non-penetration contacts (distributed contact, no
    per-face lumping). Restored/generalized from rigid_dynamics.py."""
    rigid_body = dynamic_body.rigid_body
    world_points = rigid_body.local_to_world(dynamic_body.surface_local_points)
    for static_body in static_bodies:
        local_points = static_body.rigid_body.world_to_local(world_points)
        distances, normals_local = _query_bender_box_signed_distance_and_normal(static_body, local_points)
        normals_world = static_body.rigid_body.rotate_local_to_world(normals_local)
        rigid_body = _apply_static_surface_contact_impulses(
            rigid_body,
            world_points,
            normals_world,
            static_body.rigid_body.point_velocity(world_points),
            dynamic_body.surface_weights > 0.0,
            tolerance=tolerance,
            max_iterations=max_iterations,
            distances=distances,
            dt=dt,
        )
    return rigid_body


def _solve_rigid_contacts(
    params: DFSPHParameters,
    fluid_velocities: jax.Array,
    active: jax.Array,
    boundary_positions: jax.Array,
    boundary_normals: jax.Array,
    boundary_volumes: jax.Array,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    body_force: jax.Array,
    body_torque: jax.Array,
    dt: jax.Array,
    *,
    dtype,
    diag_aval,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Native Gauss-Seidel no-slip contact solve (SolveNoSlipContacts). Seeds the
    dynamic bodies from the accumulated fluid reaction force/torque + gravity,
    then iteratively corrects both the fluid particle velocities and the rigid
    body velocity/angular velocity to enforce no-slip at each fluid<->body
    contact, converging to bender_constraint_tolerance / _max_iterations.

    Returns (fluid_velocities, body_velocities, body_angular_velocities,
    diagnostics). diagnostics[24] holds the outer-iteration count and [25] the
    final tangential residual for this step's no-slip solve.
    """
    bodies = _params_bender_bodies(params)
    body_count = len(bodies)
    inv_mass = jnp.asarray(
        [1.0 / max(float(b.rigid_body.mass), 1.0e-12) if b.rigid_body.dynamic else 0.0 for b in bodies],
        dtype=dtype,
    )
    dynamic = jnp.asarray([bool(b.rigid_body.dynamic) for b in bodies], dtype=jnp.bool_)
    # World-frame inverse inertia per body, flattened [B, 9].
    world_inertia = jnp.stack(
        [
            _world_inertia_inverse(
                jnp.asarray(b.rigid_body.body_inertia_inverse, dtype=dtype), body_rotations[i]
            ).reshape(9)
            for i, b in enumerate(bodies)
        ],
        axis=0,
    )
    gravity = jnp.asarray(params.gravity, dtype=dtype)
    n = fluid_velocities.shape[0]
    fluid_inv_mass = 1.0 / (float(params.density0) * float(params.fluid_volume))
    velocities_out, body_v_out, body_w_out, _diag = _ffi_call(
        target_name("hagelslag_bender_rigid_contact_solve", dtype),
        (
            jax.ShapeDtypeStruct((n, 3), dtype),
            jax.ShapeDtypeStruct((body_count, 3), dtype),
            jax.ShapeDtypeStruct((body_count, 3), dtype),
            diag_aval,
        ),
        fluid_velocities,
        boundary_positions,
        boundary_normals,
        boundary_volumes,
        active,
        body_positions,
        body_velocities,
        body_angular_velocities,
        inv_mass,
        world_inertia,
        dynamic,
        body_force,
        body_torque,
        gravity,
        dt,
        dtype=dtype,
        attrs={
            "active_count": int(params.active_count),
            "boundary_body_count": body_count,
            "fluid_inv_mass": float(fluid_inv_mass),
            "tolerance": float(params.bender_constraint_tolerance),
            "max_iterations": int(params.bender_constraint_max_iterations),
        },
        has_side_effect=True,
        input_layouts=(
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={0: 0},
    )
    return velocities_out, body_v_out, body_w_out, _diag


def _integrate_rigid_bodies(
    params: DFSPHParameters,
    body_positions: jax.Array,
    body_rotations: jax.Array,
    body_velocities: jax.Array,
    body_angular_velocities: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advances each dynamic Bender body's pose one step, given velocities that
    the native contact solver (_solve_rigid_contacts) has already corrected
    (fluid reaction force/torque + gravity seeding and the no-slip impulse solve
    happen there). This function runs the rigid-vs-static-container box-face
    contact solve and then integrates the pose. Static bodies unchanged."""
    bodies = _params_bender_bodies(params)
    # No dynamic body (e.g. static container only) -> nothing to integrate.
    if not any(body.rigid_body.dynamic for body in bodies):
        return body_positions, body_rotations, body_velocities, body_angular_velocities

    dtype = body_positions.dtype
    tolerance = float(params.bender_constraint_tolerance)
    max_iterations = int(params.bender_constraint_max_iterations)

    # Per-body runtime data carrying the current-step pose, so the box-face
    # contact solve sees each body's live position/orientation.
    def posed(b: int, body: Bender2019RuntimeData) -> Bender2019RuntimeData:
        rb = RigidBodyState(
            position=body_positions[b],
            rotation=body_rotations[b],
            velocity=body_velocities[b],
            angular_velocity=body_angular_velocities[b],
            mass=body.rigid_body.mass,
            body_inertia_inverse=body.rigid_body.body_inertia_inverse,
            dynamic=bool(body.rigid_body.dynamic),
        )
        return body.with_rigid_body(rb)

    posed_bodies = [posed(b, body) for b, body in enumerate(bodies)]
    static_bodies = [pb for pb in posed_bodies if not pb.rigid_body.dynamic]

    new_positions = []
    new_rotations = []
    new_velocities = []
    new_angular = []
    for pb in posed_bodies:
        rb = pb.rigid_body
        if rb.dynamic:
            # velocity/angular_velocity already carry the fluid reaction +
            # gravity + no-slip corrections from _solve_rigid_contacts. Resolve
            # non-penetration against the static container walls with the
            # box-face sequential-impulse contact solver (converges to
            # bender_constraint_tolerance/_max_iterations), then integrate pose.
            rb = _resolve_static_bender_surface_contacts(pb, static_bodies, tolerance, max_iterations, dt)
            rb = rb.integrate(dt)
        new_positions.append(rb.position)
        new_rotations.append(rb.rotation)
        new_velocities.append(rb.velocity)
        new_angular.append(rb.angular_velocity)
    return (
        jnp.stack(new_positions, axis=0),
        jnp.stack(new_rotations, axis=0),
        jnp.stack(new_velocities, axis=0),
        jnp.stack(new_angular, axis=0),
    )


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
    sort_interval: int,
) -> tuple[jax.Array, ...]:
    n = int(positions.shape[0])
    active_count = int(params.active_count)
    cache_id = int(params.neighbor_search.cache_id)
    support_radius = float(params.support_radius)
    density0 = float(params.density0)
    dtype = positions.dtype
    boundary_mode = _boundary_mode(params)
    body_count = int(body_positions.shape[0])
    diag_aval = jax.ShapeDtypeStruct((_DIAGNOSTIC_SIZE,), dtype)
    vec_aval = jax.ShapeDtypeStruct(positions.shape, dtype)
    scal_aval = jax.ShapeDtypeStruct((n,), dtype)
    bool_aval = jax.ShapeDtypeStruct((n,), jnp.bool_)
    dt_aval = jax.ShapeDtypeStruct((), dtype)
    body_vec_aval = jax.ShapeDtypeStruct((body_count, 3), dtype)
    positions, velocities, boundary_positions, boundary_volumes, boundary_velocities, boundary_normals, boundary_diag = _boundary_buffers(
        params,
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
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 9: 1},
    )

    accelerations, force_diag = _ffi_call(
        target_name("hagelslag_nonpressure_forces", dtype),
        (vec_aval, diag_aval),
        positions,
        velocities_div,
        densities,
        volumes,
        active,
        boundary_positions,
        boundary_volumes,
        boundary_velocities,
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
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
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
        body_positions,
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
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_VEC,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_SCALAR,
            _ROW_MAJOR_DT,
        ),
        output_layouts=(_ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR, _ROW_MAJOR_VEC, _ROW_MAJOR_VEC, _ROW_MAJOR_SCALAR),
        input_output_aliases={1: 0, 9: 1},
    )

    # Advance rigid bodies from the total fluid reaction (divergence + pressure).
    body_force = body_force_div + body_force_p
    body_torque = body_torque_div + body_torque_p
    # Native no-slip contact solve: seeds the dynamic bodies from the reaction
    # force/torque + gravity, then iteratively corrects both fluid particle
    # velocities and rigid body velocity/angular velocity to enforce no-slip
    # (bender_constraint_tolerance / _max_iterations). Only runs when a dynamic
    # Bender body is present -- the no-cube path is untouched (branch skips the
    # extra FFI call entirely so it isn't even traced into the step graph).
    velocities_for_integrate = velocities_pressure
    noslip_diag = jnp.zeros((_DIAGNOSTIC_SIZE,), dtype=dtype)
    if params.use_bender_boundary and any(
        b.rigid_body.dynamic for b in _params_bender_bodies(params)
    ):
        velocities_for_integrate, body_velocities, body_angular_velocities, noslip_diag = _solve_rigid_contacts(
            params,
            velocities_pressure,
            active,
            boundary_positions,
            boundary_normals,
            boundary_volumes,
            body_positions,
            body_rotations,
            body_velocities,
            body_angular_velocities,
            body_force,
            body_torque,
            dt,
            dtype=dtype,
            diag_aval=diag_aval,
        )
    (
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
    ) = _integrate_rigid_bodies(
        params,
        body_positions,
        body_rotations,
        body_velocities,
        body_angular_velocities,
        dt,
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

    diagnostics = boundary_diag + search_diag + density_diag + div_diag + force_diag + cfl_diag + pressure_diag + sort_diag + noslip_diag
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


def make_step_function(params: DFSPHParameters, *, sort_interval: int = 0):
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
            sort_interval=sort_interval,
        )

    return jax.jit(fn, donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))


def make_density_function(params: DFSPHParameters):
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
